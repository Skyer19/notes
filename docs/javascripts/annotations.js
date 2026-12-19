(function () {
  'use strict';

  // 本地标注缓存：按归一化后的页面路径保存，刷新或重新打开页面时用于恢复高亮/划线。
  var STORAGE_KEY = 'mkdocs-text-annotations:v1';
  // GitHub PAT 只保存在当前浏览器，不写入仓库或站点代码。
  var TOKEN_KEY = 'mkdocs-annotations:github-token:v1';
  // 待同步队列、GitHub 文件 sha、按页面统计都保存在这里。
  var SYNC_STATE_KEY = 'mkdocs-annotations:sync-state:v1';
  // 标注数据写在独立私有仓库，避免公开笔记仓库暴露个人标注。
  var GITHUB_OWNER = 'Skyer19';
  var GITHUB_REPO = 'notes-annotations';
  var GITHUB_BRANCH = 'main';
  var GITHUB_FILE = 'annotations.json';
  // 线上 GitHub Pages 地址带 /notes 前缀；归一化后本地和线上可对应同一篇笔记。
  var SITE_PATH_PREFIX = '/notes';
  // 上传频率：待同步变更达到 5 条立即提交；否则从第一条待同步起最多等待 10 分钟。
  var SYNC_BATCH_SIZE = 5;
  var SYNC_MAX_DELAY_MS = 10 * 60 * 1000;
  var CONTEXT_LENGTH = 40;
  var ATTR_ID = 'data-annotation-id';
  var ATTR_STYLE = 'data-annotation-style';
  var STYLE_CLASSES = {
    highlight: 'note-highlight',
    underline: 'note-underline'
  };

  var toolbar = null;
  var toolbarState = null;
  var selectionTimer = null;
  var syncButton = null;
  var historyPanel = null;
  var flushTimer = null;
  var isFlushing = false;
  var eventsBound = false;
  var subscribed = false;
  var subscribeAttempts = 0;
  var lastRemoteLoadKey = null;
  // 关闭页面时只发一次快速提交，避免 visibilitychange 和 beforeunload 重复触发。
  var unloadFlushSent = false;

  function parseStore(raw) {
    try {
      var parsed = JSON.parse(raw || '{}');
      return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {};
    } catch (e) {
      return {};
    }
  }

  function readStore() {
    try {
      return parseStore(window.localStorage.getItem(STORAGE_KEY));
    } catch (e) {
      return {};
    }
  }

  function writeStore(store) {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(store));
      return true;
    } catch (e) {
      console.warn('[annotations] Unable to save annotations:', e);
      return false;
    }
  }

  function normalizePath(pathname) {
    var path = String(pathname || '/');
    try {
      path = decodeURIComponent(path);
    } catch (e) {
      // Keep the raw path when decoding fails.
    }

    if (SITE_PATH_PREFIX && path.indexOf(SITE_PATH_PREFIX + '/') === 0) {
      path = path.slice(SITE_PATH_PREFIX.length);
    } else if (SITE_PATH_PREFIX && path === SITE_PATH_PREFIX) {
      path = '/';
    }

    path = path.replace(/index\.html$/, '');
    path = path.replace(/\/{2,}/g, '/');
    if (path.length > 1 && path.charAt(path.length - 1) === '/') path = path.slice(0, -1);
    return path || '/';
  }

  function pageKey() {
    return normalizePath(window.location.pathname);
  }

  function legacyPageKey() {
    return window.location.origin + window.location.pathname;
  }

  function migrateLegacyItems() {
    var store = readStore();
    var key = pageKey();
    var legacy = store[legacyPageKey()];
    if (legacy && !store[key]) {
      store[key] = legacy;
      delete store[legacyPageKey()];
      writeStore(store);
    }
  }

  function getItems() {
    var items = readStore()[pageKey()];
    return Array.isArray(items) ? items : [];
  }

  function setItems(items) {
    var store = readStore();
    store[pageKey()] = items;
    return writeStore(store);
  }

  function cloneItem(item) {
    return JSON.parse(JSON.stringify(item));
  }

  function findItemIndex(items, id) {
    for (var i = 0; i < items.length; i++) {
      if (items[i] && items[i].id === id) return i;
    }
    return -1;
  }

  function makeId() {
    return 'a-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 8);
  }

  function elementOf(node) {
    if (!node) return null;
    return node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
  }

  function rootOf(node) {
    var el = elementOf(node);
    return el ? el.closest('.md-content') : null;
  }

  function intersects(range, node) {
    try {
      return range.intersectsNode(node);
    } catch (e) {
      return false;
    }
  }

  function textNodesIn(root) {
    if (!root) return [];
    var doc = root.ownerDocument || document;
    var walker = doc.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode: function (node) {
        if (!node.nodeValue) return NodeFilter.FILTER_REJECT;
        var parent = node.parentElement;
        if (parent && parent.closest('script, style, noscript')) return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      }
    });
    var nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    return nodes;
  }

  function textOf(nodes) {
    return nodes.map(function (node) { return node.nodeValue; }).join('');
  }

  function offsetInNodes(root, nodes, container, offset) {
    if (container.nodeType === Node.TEXT_NODE) {
      var index = nodes.indexOf(container);
      if (index === -1) return -1;
      var total = 0;
      for (var i = 0; i < index; i++) total += nodes[i].nodeValue.length;
      return total + offset;
    }

    if (!nodes.length) return -1;
    var doc = root.ownerDocument || document;
    var probe = doc.createRange();
    try {
      probe.selectNodeContents(root);
      probe.setEnd(container, offset);
      return probe.toString().length;
    } catch (e) {
      return -1;
    }
  }

  function locateOffset(nodes, offset) {
    if (!nodes.length) return null;
    var remaining = offset;
    for (var i = 0; i < nodes.length; i++) {
      var length = nodes[i].nodeValue.length;
      if (remaining <= length) return { node: nodes[i], offset: remaining };
      remaining -= length;
    }
    var last = nodes[nodes.length - 1];
    return { node: last, offset: last.nodeValue.length };
  }

  function rangeFromOffsets(root, nodes, start, end) {
    var from = locateOffset(nodes, start);
    var to = locateOffset(nodes, end);
    if (!from || !to) return null;
    var range = (root.ownerDocument || document).createRange();
    range.setStart(from.node, from.offset);
    range.setEnd(to.node, to.offset);
    return range;
  }

  function countBefore(text, start, needle) {
    var count = 0;
    var from = 0;
    var index;
    while ((index = text.indexOf(needle, from)) !== -1 && index < start) {
      count += 1;
      from = index + 1;
    }
    return count;
  }

  function anchorFromRange(root, range) {
    var nodes = textNodesIn(root);
    var text = textOf(nodes);
    var start = offsetInNodes(root, nodes, range.startContainer, range.startOffset);
    var end = offsetInNodes(root, nodes, range.endContainer, range.endOffset);
    if (start < 0 || end <= start) return null;

    var quote = text.slice(start, end);
    if (!quote.trim()) return null;

    return {
      quote: quote,
      prefix: text.slice(Math.max(0, start - CONTEXT_LENGTH), start),
      suffix: text.slice(end, end + CONTEXT_LENGTH),
      occurrence: countBefore(text, start, quote)
    };
  }

  function findRange(root, anchor) {
    if (!anchor || typeof anchor.quote !== 'string' || !anchor.quote) return null;

    var nodes = textNodesIn(root);
    var text = textOf(nodes);
    var prefix = anchor.prefix || '';
    var suffix = anchor.suffix || '';
    var targetOccurrence = typeof anchor.occurrence === 'number' ? anchor.occurrence : 0;
    var seen = 0;
    var from = 0;
    var index;

    while ((index = text.indexOf(anchor.quote, from)) !== -1) {
      var before = text.slice(Math.max(0, index - prefix.length), index);
      var after = text.slice(index + anchor.quote.length, index + anchor.quote.length + suffix.length);

      if (before.endsWith(prefix) && after.startsWith(suffix)) {
        if (seen === targetOccurrence) {
          return rangeFromOffsets(root, nodes, index, index + anchor.quote.length);
        }
        seen += 1;
      }

      from = index + 1;
    }

    return null;
  }

  function classForStyle(style) {
    return STYLE_CLASSES[style] || STYLE_CLASSES.highlight;
  }

  function wrapRange(range, id, style) {
    var doc = range.startContainer.ownerDocument || document;
    var root = rootOf(range.commonAncestorContainer) || doc.querySelector('.md-content');
    if (!root) return false;

    var nodes = textNodesIn(root).filter(function (node) {
      return intersects(range, node);
    });

    var wrapped = false;

    nodes.forEach(function (node) {
      var start = node === range.startContainer ? range.startOffset : 0;
      var end = node === range.endContainer ? range.endOffset : node.nodeValue.length;
      if (start >= end) return;

      var target = node;
      if (end < target.nodeValue.length) target.splitText(end);
      if (start > 0) target = target.splitText(start);

      var mark = doc.createElement('mark');
      mark.className = classForStyle(style);
      mark.setAttribute(ATTR_ID, id);
      mark.setAttribute(ATTR_STYLE, style);
      target.parentNode.insertBefore(mark, target);
      mark.appendChild(target);
      wrapped = true;
    });

    return wrapped;
  }

  function unwrapMark(mark) {
    var parent = mark.parentNode;
    if (!parent) return;
    while (mark.firstChild) parent.insertBefore(mark.firstChild, mark);
    parent.removeChild(mark);
    parent.normalize();
  }

  function overlappingMarks(root, range) {
    if (!root || !range) return [];
    var marks = root.querySelectorAll('mark[' + ATTR_ID + ']');
    return Array.prototype.filter.call(marks, function (mark) {
      return intersects(range, mark);
    });
  }

  function removeItemsByIds(ids) {
    if (!ids.length) return;
    var idSet = {};
    ids.forEach(function (id) { idSet[id] = true; });
    setItems(getItems().filter(function (item) { return !idSet[item.id]; }));
  }

  function clearSelection() {
    var selection = window.getSelection();
    if (selection && selection.removeAllRanges) selection.removeAllRanges();
  }

  function getToken() {
    try {
      return window.localStorage.getItem(TOKEN_KEY) || '';
    } catch (e) {
      return '';
    }
  }

  function setToken(token) {
    window.localStorage.setItem(TOKEN_KEY, token);
  }

  function isConnected() {
    return !!getToken();
  }

  function getSyncState() {
    var raw = {};
    try {
      raw = parseStore(window.localStorage.getItem(SYNC_STATE_KEY));
    } catch (e) {
      raw = {};
    }

    return {
      version: 1,
      pending: raw.pending && typeof raw.pending === 'object' && !Array.isArray(raw.pending) ? raw.pending : {},
      remote: raw.remote && typeof raw.remote === 'object' && !Array.isArray(raw.remote) ? raw.remote : {},
      pages: raw.pages && typeof raw.pages === 'object' && !Array.isArray(raw.pages) ? raw.pages : {},
      sha: raw.sha || null,
      firstPendingAt: raw.firstPendingAt || null,
      lastSyncAt: raw.lastSyncAt || null,
      error: raw.error || null,
      stats: {
        added: raw.stats && raw.stats.added ? raw.stats.added : 0,
        deleted: raw.stats && raw.stats.deleted ? raw.stats.deleted : 0,
        cancelled: raw.stats && raw.stats.cancelled ? raw.stats.cancelled : 0,
        committed: raw.stats && raw.stats.committed ? raw.stats.committed : 0
      }
    };
  }

  function setSyncState(state) {
    try {
      window.localStorage.setItem(SYNC_STATE_KEY, JSON.stringify(state));
      return true;
    } catch (e) {
      console.warn('[annotations] Unable to save sync state:', e);
      return false;
    }
  }

  function touchSyncState(state) {
    if (!state.firstPendingAt) state.firstPendingAt = Date.now();
    state.error = null;
  }

  function pendingCount(state) {
    return Object.keys((state && state.pending) || {}).length;
  }

  function ensurePageStatsIn(state, page) {
    if (!state.pages) state.pages = {};
    if (!state.pages[page]) {
      state.pages[page] = {
        added: 0,
        deleted: 0,
        cancelled: 0,
        committed: 0,
        updatedAt: null
      };
    }
    return state.pages[page];
  }

  function bumpPageStatIn(state, page, field, amount) {
    var stats = ensurePageStatsIn(state, page);
    stats[field] = (stats[field] || 0) + (amount || 1);
    stats.updatedAt = new Date().toISOString();
  }

  function getItemsForPage(page) {
    var items = readStore()[page];
    return Array.isArray(items) ? items : [];
  }

  function displayPage(page) {
    if (page === '/') return '首页';
    return String(page || '').replace(/^\//, '');
  }

  // 面板明细统计：修改次数 = 已提交 + 待同步；被抵消的操作不计入修改次数，只保留在明细里。
  function collectModifiedPages() {
    var state = getSyncState();
    var seen = {};

    Object.keys(state.pages || {}).forEach(function (page) { seen[page] = true; });
    Object.keys(state.remote || {}).forEach(function (page) { seen[page] = true; });
    Object.keys(readStore()).forEach(function (page) { seen[page] = true; });
    Object.keys(state.pending || {}).forEach(function (id) {
      var op = state.pending[id] || {};
      seen[op.page || pageKey()] = true;
    });

    var rows = [];
    Object.keys(seen).forEach(function (page) {
      var stats = (state.pages && state.pages[page]) || {};
      var pendingForPage = 0;

      Object.keys(state.pending || {}).forEach(function (id) {
        var op = state.pending[id] || {};
        if ((op.page || pageKey()) === page) pendingForPage += 1;
      });

      var remoteItems = state.remote && Array.isArray(state.remote[page]) ? state.remote[page] : [];
      var itemCount = remoteItems.length || getItemsForPage(page).length;
      var modifications = (stats.committed || 0) + pendingForPage;

      if (!modifications && !itemCount && !(stats.cancelled || 0)) return;

      rows.push({
        page: page,
        modifications: modifications,
        pending: pendingForPage,
        added: stats.added || 0,
        deleted: stats.deleted || 0,
        cancelled: stats.cancelled || 0,
        committed: stats.committed || 0,
        itemCount: itemCount
      });
    });

    rows.sort(function (a, b) {
      return (b.modifications - a.modifications) || a.page.localeCompare(b.page);
    });

    return rows;
  }

  function remoteHasId(id) {
    var state = getSyncState();
    var items = (state.remote && state.remote[pageKey()]) || [];
    return findItemIndex(items, id) !== -1;
  }

  // 新增标注进入待同步队列；page 字段用于按页面分组提交。
  function queueCreate(item) {
    if (!isConnected()) return;
    var state = getSyncState();
    var key = pageKey();
    var existing = state.pending[item.id];
    state.pending[item.id] = {
      op: existing && existing.op === 'create' ? 'create' : (remoteHasId(item.id) ? 'update' : 'create'),
      page: key,
      item: cloneItem(item),
      updatedAt: item.updatedAt || item.createdAt || new Date().toISOString()
    };
    if (!existing) {
      state.stats.added += 1;
      bumpPageStatIn(state, key, 'added', 1);
    }
    touchSyncState(state);
    setSyncState(state);
    updateSyncStatus();
    scheduleFlush();
  }

  // 删除标注：若原标注尚未上传（pending 中是 create），直接抵消，不产生 GitHub 提交。
  function queueDelete(ids) {
    if (!isConnected() || !ids.length) return;
    var state = getSyncState();
    var key = pageKey();
    var now = new Date().toISOString();

    ids.forEach(function (id) {
      var existing = state.pending[id];
      if (existing && existing.op === 'create') {
        delete state.pending[id];
        state.stats.cancelled += 1;
        bumpPageStatIn(state, key, 'cancelled', 1);
      } else {
        state.pending[id] = {
          op: 'delete',
          page: key,
          id: id,
          updatedAt: now
        };
        state.stats.deleted += 1;
        bumpPageStatIn(state, key, 'deleted', 1);
      }
    });

    if (pendingCount(state)) touchSyncState(state);
    setSyncState(state);
    updateSyncStatus();
    scheduleFlush();
  }

  function applyPendingToItems(items, pending) {
    var result = Array.isArray(items) ? items.map(cloneItem) : [];
    Object.keys(pending || {}).forEach(function (id) {
      var op = pending[id];
      if (!op) return;

      if (op.op === 'delete') {
        result = result.filter(function (item) { return item.id !== id; });
        return;
      }

      var index = findItemIndex(result, id);
      if (index >= 0) result[index] = cloneItem(op.item);
      else result.push(cloneItem(op.item));
    });
    return result;
  }

  // 判断一个待同步操作是否已经体现在远端数据里，用于清理 keepalive 提交留下的 pending。
  function isPendingApplied(op, remoteItems) {
    if (!op) return false;
    var items = Array.isArray(remoteItems) ? remoteItems : [];
    if (op.op === 'delete') return findItemIndex(items, op.id) === -1;
    if (!op.item) return false;
    var index = findItemIndex(items, op.item.id);
    if (index === -1) return false;
    return JSON.stringify(items[index]) === JSON.stringify(op.item);
  }

  // 关闭页面时不再先 GET 再 PUT，而是用本地缓存的 sha 直接构造完整 JSON 做一次 PUT。
  function buildRemoteDataFromState(state) {
    var pages = {};

    Object.keys((state && state.remote) || {}).forEach(function (page) {
      pages[page] = (state.remote[page] || []).map(cloneItem);
    });

    Object.keys(readStore()).forEach(function (page) {
      if (!pages[page]) pages[page] = [];
      getItemsForPage(page).forEach(function (item) {
        if (findItemIndex(pages[page], item.id) === -1) pages[page].push(cloneItem(item));
      });
    });

    Object.keys((state && state.pending) || {}).forEach(function (id) {
      var op = state.pending[id] || {};
      var targetPage = op.page || pageKey();
      var one = {};
      one[id] = op;
      if (!pages[targetPage]) pages[targetPage] = [];
      pages[targetPage] = applyPendingToItems(pages[targetPage], one);
    });

    return { version: 1, pages: pages };
  }

  // 页面隐藏/关闭时的快速提交：使用 keepalive 直接 PUT，成功后下次加载再清理 pending。
  function flushOnExit() {
    if (unloadFlushSent || !isConnected()) return;
    var state = getSyncState();
    if (!pendingCount(state)) return;
    unloadFlushSent = true;

    putRemoteFile(buildRemoteDataFromState(state), state.sha, true).catch(function (error) {
      console.warn('[annotations] Exit flush failed; changes stay pending:', error);
    });
  }

  function utf8ToBase64(text) {
    var bytes = new TextEncoder().encode(text);
    var binary = '';
    for (var i = 0; i < bytes.length; i++) binary += String.fromCharCode(bytes[i]);
    return btoa(binary);
  }

  function base64ToUtf8(text) {
    var binary = atob(String(text || '').replace(/\s/g, ''));
    var bytes = new Uint8Array(binary.length);
    for (var i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return new TextDecoder().decode(bytes);
  }

  function apiFetch(path, options) {
    options = options || {};
    var token = getToken();
    if (!token) return Promise.reject(new Error('GitHub token is not configured'));

    var headers = {
      Accept: 'application/vnd.github+json',
      Authorization: 'Bearer ' + token,
      'X-GitHub-Api-Version': '2022-11-28'
    };
    if (options.body) headers['Content-Type'] = 'application/json';

    var init = {
      method: options.method || 'GET',
      headers: headers,
      body: options.body ? JSON.stringify(options.body) : undefined
    };
    // 页面关闭时带上 keepalive，让浏览器尽量把这次 PUT 发完。
    if (options.keepalive) init.keepalive = true;

    return fetch('https://api.github.com' + path, init).then(function (response) {
      if (options.allow404 && response.status === 404) return null;
      if (!response.ok) {
        return response.json().catch(function () { return {}; }).then(function (data) {
          var error = new Error((data && data.message) || ('HTTP ' + response.status));
          error.status = response.status;
          throw error;
        });
      }
      if (response.status === 204) return null;
      return response.json();
    });
  }

  function remoteApiPath() {
    return '/repos/' + GITHUB_OWNER + '/' + GITHUB_REPO + '/contents/' + GITHUB_FILE;
  }

  function fetchRemoteFile() {
    return apiFetch(remoteApiPath() + '?ref=' + encodeURIComponent(GITHUB_BRANCH), { allow404: true });
  }

  function parseRemoteResponse(response) {
    if (!response || !response.content) {
      return { data: { version: 1, pages: {} }, sha: null };
    }

    var parsed;
    try {
      parsed = JSON.parse(base64ToUtf8(response.content));
    } catch (e) {
      parsed = { version: 1, pages: {} };
    }

    if (!parsed || typeof parsed !== 'object' || !parsed.pages || typeof parsed.pages !== 'object') {
      parsed = { version: 1, pages: {} };
    }

    return { data: parsed, sha: response.sha || null };
  }

  function putRemoteFile(data, sha, keepalive) {
    var body = {
      message: 'chore: update note annotations',
      content: utf8ToBase64(JSON.stringify(data, null, 2)),
      branch: GITHUB_BRANCH
    };
    if (sha) body.sha = sha;
    return apiFetch(remoteApiPath(), { method: 'PUT', body: body, keepalive: keepalive });
  }

  function ensureSyncButton() {
    if (syncButton) return syncButton;

    syncButton = document.createElement('button');
    syncButton.type = 'button';
    syncButton.className = 'annotation-sync-status';
    syncButton.addEventListener('click', function () {
      if (historyPanel && !historyPanel.hidden) {
        hideHistoryPanel();
        return;
      }
      showHistoryPanel();
    });

    document.body.appendChild(syncButton);
    return syncButton;
  }

  function updateSyncStatus(overrideText) {
    if (!document.body) return;
    var button = ensureSyncButton();
    var state = getSyncState();
    var stats = state.stats || {};

    button.title =
      '添加 ' + (stats.added || 0) +
      ' / 删除 ' + (stats.deleted || 0) +
      ' / 抵消 ' + (stats.cancelled || 0) +
      ' / 已提交 ' + (stats.committed || 0);

    button.classList.toggle('is-error', !!state.error);

    if (historyPanel && !historyPanel.hidden) renderHistoryPanel();

    if (overrideText) {
      button.textContent = overrideText;
      return;
    }

    if (!isConnected()) {
      button.textContent = '连接 GitHub';
      return;
    }

    var count = pendingCount(state);
    if (count) button.textContent = '待同步 ' + count;
    else if (state.error) button.textContent = '同步失败，点击重试';
    else button.textContent = '已同步';
  }

  function createPanelButton(action, text, className) {
    var button = document.createElement('button');
    button.type = 'button';
    button.setAttribute('data-action', action);
    button.textContent = text;
    if (className) button.className = className;
    return button;
  }

  function ensureHistoryPanel() {
    if (historyPanel) return historyPanel;

    historyPanel = document.createElement('div');
    historyPanel.className = 'annotation-history-panel';
    historyPanel.hidden = true;

    var header = document.createElement('div');
    header.className = 'annotation-history-header';
    var title = document.createElement('strong');
    title.textContent = '标注修改记录';
    header.appendChild(title);
    header.appendChild(createPanelButton('close', '关闭', 'annotation-history-close'));

    var table = document.createElement('table');
    table.className = 'annotation-history-table';
    var thead = document.createElement('thead');
    var headRow = document.createElement('tr');
    ['页面', '修改次数'].forEach(function (text) {
      var th = document.createElement('th');
      th.textContent = text;
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    var tbody = document.createElement('tbody');
    tbody.className = 'annotation-history-body';
    table.appendChild(thead);
    table.appendChild(tbody);

    var footer = document.createElement('div');
    footer.className = 'annotation-history-footer';
    footer.appendChild(createPanelButton('sync', '立即同步', 'annotation-history-sync'));

    historyPanel.appendChild(header);
    historyPanel.appendChild(table);
    historyPanel.appendChild(footer);

    historyPanel.addEventListener('click', function (event) {
      var target = event.target && event.target.closest ? event.target : null;
      var button = target ? target.closest('button[data-action]') : null;
      if (!button) return;

      var action = button.getAttribute('data-action');
      if (action === 'close') hideHistoryPanel();
      if (action === 'sync') {
        if (!isConnected()) connectGitHub();
        else if (pendingCount(getSyncState())) flushNow();
        else loadFromGitHub(true);
      }
    });

    document.body.appendChild(historyPanel);
    return historyPanel;
  }

  function renderHistoryPanel() {
    var panel = ensureHistoryPanel();
    var state = getSyncState();
    var syncButtonInPanel = panel.querySelector('button[data-action="sync"]');

    if (!isConnected()) syncButtonInPanel.textContent = '连接 GitHub';
    else syncButtonInPanel.textContent = pendingCount(state) ? '立即同步' : '重新拉取';

    var tbody = panel.querySelector('.annotation-history-body');
    while (tbody.firstChild) tbody.removeChild(tbody.firstChild);

    var rows = collectModifiedPages();
    if (!rows.length) {
      var tr = document.createElement('tr');
      var td = document.createElement('td');
      td.colSpan = 2;
      td.className = 'annotation-history-empty';
      td.textContent = '暂无修改记录';
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    rows.forEach(function (row) {
      var tr = document.createElement('tr');
      var pageCell = document.createElement('td');
      pageCell.textContent = displayPage(row.page);
      pageCell.title = row.page;

      var countCell = document.createElement('td');
      countCell.textContent = String(row.modifications);
      countCell.title =
        '新增 ' + row.added +
        ' / 删除 ' + row.deleted +
        ' / 抵消 ' + row.cancelled +
        ' / 已提交 ' + row.committed +
        ' / 待同步 ' + row.pending +
        ' / 标注 ' + row.itemCount;

      tr.appendChild(pageCell);
      tr.appendChild(countCell);
      tbody.appendChild(tr);
    });
  }

  function showHistoryPanel() {
    var panel = ensureHistoryPanel();
    renderHistoryPanel();
    panel.hidden = false;
  }

  function hideHistoryPanel() {
    if (historyPanel) historyPanel.hidden = true;
  }

  function connectGitHub() {
    var token = window.prompt(
      '请输入 Fine-grained PAT：只授权 Skyer19/notes-annotations 仓库的 Contents 读写权限。Token 只保存在当前浏览器。'
    );
    if (!token || !token.trim()) return;

    setToken(token.trim());
    var state = getSyncState();
    state.error = null;
    setSyncState(state);
    updateSyncStatus('连接中...');
    loadFromGitHub(true);
  }

  // 上传触发：达到 5 条立即提交；否则按第一条待同步时间计算 10 分钟倒计时。
  function scheduleFlush() {
    if (!isConnected()) return;
    var state = getSyncState();
    var count = pendingCount(state);
    if (!count) return;

    if (count >= SYNC_BATCH_SIZE) {
      flushNow();
      return;
    }

    if (flushTimer) window.clearTimeout(flushTimer);
    var elapsed = Date.now() - (state.firstPendingAt || Date.now());
    var delay = Math.max(1000, SYNC_MAX_DELAY_MS - elapsed);
    flushTimer = window.setTimeout(function () { flushNow(); }, delay);
  }

  // 一次提交会把所有页面的待同步变更合并写入 annotations.json，减少 GitHub commit 数量。
  function flushNow(retryOnConflict) {
    if (isFlushing || !isConnected()) return Promise.resolve(false);

    var state = getSyncState();
    var pending = state.pending || {};
    var ids = Object.keys(pending);
    if (!ids.length) return Promise.resolve(false);

    if (flushTimer) {
      window.clearTimeout(flushTimer);
      flushTimer = null;
    }

    var groups = {};
    ids.forEach(function (id) {
      var op = pending[id] || {};
      var targetPage = op.page || pageKey();
      if (!groups[targetPage]) groups[targetPage] = {};
      groups[targetPage][id] = op;
    });

    isFlushing = true;
    updateSyncStatus('同步中...');

    return fetchRemoteFile().then(function (response) {
      var parsed = parseRemoteResponse(response);
      var pages = parsed.data.pages || {};
      var mergedByPage = {};

      Object.keys(groups).forEach(function (targetPage) {
        var baseItems = Array.isArray(pages[targetPage]) ? pages[targetPage] : [];
        var merged = applyPendingToItems(baseItems, groups[targetPage]);

        getItemsForPage(targetPage).forEach(function (item) {
          if (findItemIndex(merged, item.id) === -1) merged.push(cloneItem(item));
        });

        mergedByPage[targetPage] = merged;
        pages[targetPage] = merged;
      });

      return putRemoteFile(parsed.data, parsed.sha).then(function (result) {
        state.sha = result && result.sha ? result.sha : parsed.sha;
        state.pending = {};
        state.firstPendingAt = null;
        state.remote = state.remote || {};

        Object.keys(groups).forEach(function (targetPage) {
          state.remote[targetPage] = mergedByPage[targetPage].map(cloneItem);
          bumpPageStatIn(state, targetPage, 'committed', Object.keys(groups[targetPage]).length);
        });

        state.lastSyncAt = new Date().toISOString();
        state.stats.committed += ids.length;
        state.error = null;
        setSyncState(state);

        isFlushing = false;
        updateSyncStatus();
        return true;
      });
    }).catch(function (error) {
      isFlushing = false;

      if (error && error.status === 409 && !retryOnConflict) {
        return flushNow(true);
      }

      state.error = error && error.message ? error.message : String(error);
      setSyncState(state);
      console.warn('[annotations] GitHub sync failed:', error);
      updateSyncStatus();
      return false;
    });
  }

  function loadFromGitHub(force) {
    if (!isConnected()) return Promise.resolve(false);

    var key = pageKey();
    if (!force && lastRemoteLoadKey === key) return Promise.resolve(false);
    lastRemoteLoadKey = key;

    return fetchRemoteFile().then(function (response) {
      var parsed = parseRemoteResponse(response);
      var remoteItems = parsed.data.pages && Array.isArray(parsed.data.pages[key]) ? parsed.data.pages[key] : [];
      var state = getSyncState();
      var pending = state.pending || {};

      // 上次关闭页面时可能已用 keepalive 提交过；远端已有结果就清理对应 pending，避免重复提交。
      Object.keys(pending).forEach(function (id) {
        var op = pending[id] || {};
        var targetPage = op.page || key;
        var targetItems = parsed.data.pages && Array.isArray(parsed.data.pages[targetPage]) ? parsed.data.pages[targetPage] : [];
        if (isPendingApplied(op, targetItems)) {
          delete pending[id];
          state.stats.committed += 1;
          bumpPageStatIn(state, targetPage, 'committed', 1);
        }
      });

      var pagePending = {};

      Object.keys(pending).forEach(function (id) {
        var op = pending[id] || {};
        if ((op.page || key) === key) pagePending[id] = op;
      });

      var merged = applyPendingToItems(remoteItems, pagePending);

      getItems().forEach(function (item) {
        if (findItemIndex(merged, item.id) === -1 && !pending[item.id]) {
          pending[item.id] = {
            op: 'create',
            page: key,
            item: cloneItem(item),
            updatedAt: item.updatedAt || item.createdAt || new Date().toISOString()
          };
          bumpPageStatIn(state, key, 'added', 1);
          merged.push(cloneItem(item));
        }
      });

      state.pending = pending;
      state.sha = parsed.sha;
      state.remote = state.remote || {};
      state.remote[key] = remoteItems.map(cloneItem);
      state.error = null;
      if (pendingCount(state)) touchSyncState(state);
      setSyncState(state);
      setItems(merged);
      restoreAnnotations(document);
      updateSyncStatus();
      scheduleFlush();
      return true;
    }).catch(function (error) {
      var state = getSyncState();
      state.error = error && error.message ? error.message : String(error);
      setSyncState(state);
      console.warn('[annotations] GitHub load failed:', error);
      updateSyncStatus();
      return false;
    });
  }

  // 改样式按“删除旧标注 + 新增新标注”处理，因此会计入 2 条待同步变更。
  function applyStyle(state, style) {
    if (!state || !state.root || !state.range) return;

    var anchor = anchorFromRange(state.root, state.range);
    if (!anchor) return;

    var marks = overlappingMarks(state.root, state.range);
    var ids = marks.map(function (mark) { return mark.getAttribute(ATTR_ID); });
    marks.forEach(unwrapMark);
    removeItemsByIds(ids);
    queueDelete(ids);

    var freshRange = findRange(state.root, anchor);
    if (!freshRange) return;

    var id = makeId();
    var now = new Date().toISOString();
    var item = {
      id: id,
      style: style,
      createdAt: now,
      updatedAt: now,
      quote: anchor.quote,
      prefix: anchor.prefix,
      suffix: anchor.suffix,
      occurrence: anchor.occurrence
    };

    if (!wrapRange(freshRange, id, style)) return;

    var items = getItems();
    items.push(item);
    setItems(items);
    queueCreate(item);

    clearSelection();
    hideToolbar();
  }

  function removeOverlapping(state) {
    if (!state || !state.root || !state.range) return;
    var marks = overlappingMarks(state.root, state.range);
    var ids = marks.map(function (mark) { return mark.getAttribute(ATTR_ID); });
    marks.forEach(unwrapMark);
    removeItemsByIds(ids);
    queueDelete(ids);
    clearSelection();
    hideToolbar();
  }

  function restoreAnnotations(doc) {
    if (!doc || !doc.querySelector) return;
    var root = doc.querySelector('.md-content');
    if (!root) return;

    getItems().forEach(function (item) {
      var selector = 'mark[' + ATTR_ID + '="' + item.id + '"]';
      if (root.querySelector(selector)) return;

      var range = findRange(root, item);
      if (range) wrapRange(range, item.id, item.style);
    });
  }

  function createToolbarButton(action, text) {
    var button = document.createElement('button');
    button.type = 'button';
    button.setAttribute('data-action', action);
    button.textContent = text;
    return button;
  }

  function ensureToolbar() {
    if (toolbar) return toolbar;

    toolbar = document.createElement('div');
    toolbar.className = 'annotation-toolbar';
    toolbar.hidden = true;
    toolbar.appendChild(createToolbarButton('highlight', '高亮'));
    toolbar.appendChild(createToolbarButton('underline', '划线'));
    toolbar.appendChild(createToolbarButton('remove', '移除标记'));

    toolbar.addEventListener('mousedown', function (event) {
      event.preventDefault();
    });

    toolbar.addEventListener('click', function (event) {
      event.stopPropagation();
      var target = event.target && event.target.closest ? event.target : null;
      var button = target ? target.closest('button[data-action]') : null;
      if (!button || !toolbarState) return;

      var action = button.getAttribute('data-action');
      if (action === 'highlight') applyStyle(toolbarState, 'highlight');
      if (action === 'underline') applyStyle(toolbarState, 'underline');
      if (action === 'remove') removeOverlapping(toolbarState);
    });

    document.body.appendChild(toolbar);
    return toolbar;
  }

  function showToolbar(rect, state) {
    var el = ensureToolbar();
    toolbarState = state;

    var hasMarks = overlappingMarks(state.root, state.range).length > 0;
    el.querySelector('button[data-action="remove"]').hidden = !hasMarks;
    el.hidden = false;

    var width = el.offsetWidth;
    var height = el.offsetHeight;
    var left = rect.left + rect.width / 2 - width / 2;
    var top = rect.top - height - 8;

    if (top < 8) top = rect.bottom + 8;

    var maxLeft = Math.max(8, window.innerWidth - width - 8);
    var maxTop = Math.max(8, window.innerHeight - height - 8);

    el.style.left = Math.max(8, Math.min(left, maxLeft)) + 'px';
    el.style.top = Math.max(8, Math.min(top, maxTop)) + 'px';
  }

  function hideToolbar() {
    toolbarState = null;
    if (toolbar) toolbar.hidden = true;
  }

  function updateToolbarForSelection() {
    var selection = window.getSelection();
    if (!selection || selection.isCollapsed || !selection.rangeCount) {
      hideToolbar();
      return;
    }

    var range = selection.getRangeAt(0);
    var root = rootOf(range.commonAncestorContainer);
    if (!root || !root.contains(range.startContainer) || !root.contains(range.endContainer)) {
      hideToolbar();
      return;
    }

    if (!selection.toString().trim()) {
      hideToolbar();
      return;
    }

    var rect = range.getBoundingClientRect();
    if (!rect || (!rect.width && !rect.height)) {
      hideToolbar();
      return;
    }

    showToolbar(rect, {
      root: root,
      range: range.cloneRange()
    });
  }

  function onSelectionChange() {
    if (selectionTimer) window.clearTimeout(selectionTimer);
    selectionTimer = window.setTimeout(updateToolbarForSelection, 80);
  }

  function bindEvents() {
    if (eventsBound) return;
    eventsBound = true;

    document.addEventListener('selectionchange', onSelectionChange);
    document.addEventListener('pointerdown', function (event) {
      if (toolbar && !toolbar.hidden && !toolbar.contains(event.target)) hideToolbar();
      if (
        historyPanel && !historyPanel.hidden &&
        !historyPanel.contains(event.target) &&
        (!syncButton || !syncButton.contains(event.target))
      ) hideHistoryPanel();
    });
    // 页面切到后台或关闭时只发一次 keepalive PUT，避免两阶段请求被浏览器中断。
    document.addEventListener('visibilitychange', function () {
      if (document.visibilityState === 'hidden') flushOnExit();
    });
    window.addEventListener('scroll', hideToolbar, true);
    window.addEventListener('resize', hideToolbar);
    window.addEventListener('beforeunload', flushOnExit);
  }

  function trySubscribe() {
    if (subscribed) return;
    if (window.document$ && typeof window.document$.subscribe === 'function') {
      subscribed = true;
      window.document$.subscribe(function (doc) {
        restoreAnnotations(doc || document);
        loadFromGitHub();
      });
      return;
    }
    if (subscribeAttempts++ < 100) window.setTimeout(trySubscribe, 50);
  }

  function init() {
    migrateLegacyItems();
    bindEvents();
    restoreAnnotations(document);
    updateSyncStatus();
    trySubscribe();
    if (isConnected()) loadFromGitHub();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
