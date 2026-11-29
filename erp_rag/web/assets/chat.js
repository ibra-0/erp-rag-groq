"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const names = {tfidf: "TF-IDF", semantic: "E5 · в памяти", pgvector: "E5 · PostgreSQL", hybrid: "Hybrid RRF"};
  const descriptions = {
    tfidf: "Поиск по словам и символьным совпадениям. Наш базовый вариант.",
    semantic: "Смысловой поиск через локальную E5. Модель должна быть в кэше.",
    pgvector: "Смысловой поиск по сохранённому снимку в PostgreSQL.",
    hybrid: "Объединение позиций TF-IDF и E5. RRF score — отдельная шкала."
  };
  let busy = false;
  let sequence = 0;
  const elements = [$('retriever'), $('top-k'), $('min-score'), ...document.querySelectorAll('input[name="mode"]')];
  const offline = () => document.querySelector('input[name="mode"]:checked').value === "retrieval";

  function node(tag, className, text) {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (text !== undefined) item.textContent = text;
    return item;
  }

  function setBusy(value) {
    busy = value;
    $('send').disabled = value;
    $('send').textContent = value ? "Обрабатываем…" : "Отправить";
    $('clear-chat').disabled = value || !$('messages').children.length;
    elements.forEach((element) => { element.disabled = value; });
    $('messages').setAttribute('aria-busy', String(value));
  }

  function updateControls(resetThreshold = false) {
    const backend = $('retriever').value;
    if (resetThreshold) $('min-score').value = '';
    $('retriever-help').textContent = descriptions[backend];
    $('mode-help').textContent = offline() ? "Найденные фрагменты без обращения к Groq." : "Ответ на основе документов через облачный API.";
    $('min-score').max = backend === 'hybrid' ? String(2 / 61) : '1';
    $('min-score').placeholder = backend === 'tfidf' ? 'Из .env' : (offline() ? '0 — для анализа' : 'Задайте явно');
    $('threshold-help').textContent = backend === 'tfidf' ? "Оставьте пустым, чтобы использовать настройку TF-IDF." :
      backend === 'hybrid' ? "Шкала RRF: максимум ≈ 0.032787. Порог 0.18 здесь неприменим." : "Cosine similarity — не вероятность ответа. Порог TF-IDF сюда не переносится.";
    $('experiment-note').hidden = backend === 'tfidf' || offline();
    $('form-error').hidden = true;
  }

  function showFormError(message) {
    $('form-error').textContent = message;
    $('form-error').hidden = false;
  }

  function scrollToMessage(article) {
    article.scrollIntoView({behavior: 'smooth', block: 'start'});
  }

  function message(role, text, badge) {
    $('welcome').hidden = true;
    const article = node('article', `message ${role}`);
    article.id = `message-${++sequence}`;
    const label = node('div', 'message-label');
    if (role === 'assistant') label.append(node('span', 'mini-mark', 'ERP'));
    label.append(node('span', '', role === 'user' ? 'Вы' : 'ERP Assistant'));
    if (badge) label.append(node('span', 'message-badge', badge));
    const body = node('div', 'message-body');
    const content = node('div', 'message-text', text || '');
    body.append(content);
    article.append(label, body);
    $('messages').append(article);
    return {article, body, content};
  }

  function renderAnswer(view, data) {
    view.body.replaceChildren();
    if (data.refused) view.article.classList.add('refused');
    const content = node('div', 'message-text');
    const sourceElements = new Map();
    const sourceList = node('div', 'source-list');
    if (data.sources.length) {
      sourceList.append(node('p', 'sources-title', `ИСТОЧНИКИ · ${data.sources.length}`));
      for (const source of data.sources) {
        const details = node('details', 'source');
        details.id = `${view.article.id}-${source.id}`;
        const summary = node('summary');
        summary.append(node('strong', '', `[${source.id}] ${source.source}`),
          node('span', 'source-location', `Строки ${source.start_line}–${source.end_line}`));
        const scoreName = data.score_type === 'rrf' ? 'RRF' : (data.score_type === 'tfidf_blended_cosine' ? 'TF-IDF' : 'Cosine');
        details.append(summary, node('span', 'source-score', `${scoreName}: ${source.score.toFixed(6)}`), node('p', '', source.text));
        sourceList.append(details);
        sourceElements.set(source.id, details);
      }
    }
    const text = data.answer || (data.refused ? "В базе недостаточно контекста. Уточните вопрос или добавьте документы." :
      `Поиск нашёл ${data.sources.length} фрагм. Раскройте источники, чтобы прочитать исходный текст.`);
    // Model output, source text and file names never enter innerHTML.
    const pieces = text.split(/(\[S\d+\])/g);
    for (const piece of pieces) {
      const sid = piece.startsWith('[S') && piece.endsWith(']') ? piece.slice(1, -1) : '';
      if (sourceElements.has(sid)) {
        const citation = node('button', 'citation', piece);
        citation.type = 'button';
        citation.setAttribute('aria-label', `Показать источник ${sid}`);
        citation.addEventListener('click', () => {
          const target = sourceElements.get(sid);
          target.open = true;
          target.scrollIntoView({behavior: 'smooth', block: 'nearest'});
          target.querySelector('summary').focus({preventScroll: true});
        });
        content.append(citation);
      } else content.append(document.createTextNode(piece));
    }
    view.body.append(content);
    const meta = node('div', 'message-meta');
    meta.append(node('span', '', names[data.retriever]),
      node('span', '', data.mode === 'retrieval' ? 'Только поиск' : 'Ответ Groq'),
      node('span', '', `${(data.elapsed_ms / 1000).toFixed(2)} с`));
    if (data.refused) meta.append(node('span', '', data.reason === 'model_refusal' ? 'Отказ модели' : 'Недостаточно контекста'));
    view.body.append(meta);
    if (data.sources.length) view.body.append(sourceList);
  }

  function parseError(data, status) {
    const detail = data && data.detail;
    if (detail && typeof detail.message === 'string') return detail.message;
    return `Не удалось обработать запрос (HTTP ${status}).`;
  }

  async function submit(event) {
    if (event) event.preventDefault();
    if (busy) return;
    const question = $('question').value.trim();
    if (!question || question.length > 2000) {
      showFormError('Введите вопрос длиной от 1 до 2000 символов.');
      $('question').focus(); return;
    }
    const backend = $('retriever').value;
    const topK = Number($('top-k').value);
    if (!Number.isInteger(topK) || topK < 1 || topK > 10) {
      showFormError('Top-k должен быть целым числом от 1 до 10.'); $('top-k').focus(); return;
    }
    const rawThreshold = $('min-score').value.trim();
    if (backend !== 'tfidf' && !offline() && rawThreshold === '') {
      $('settings').open = true;
      showFormError('Задайте порог для выбранного поиска или переключитесь в «Только поиск».');
      $('min-score').focus(); return;
    }
    const payload = {question, retriever: backend, top_k: topK, offline: offline()};
    if (rawThreshold !== '') {
      const threshold = Number(rawThreshold);
      const maximum = backend === 'hybrid' ? 2 / 61 : 1;
      if (!Number.isFinite(threshold) || threshold < 0 || threshold > maximum) {
        showFormError(backend === 'hybrid' ? 'Порог RRF должен быть от 0 до 2/61 (≈ 0.032787).' : 'Порог должен быть от 0 до 1.');
        $('min-score').focus(); return;
      }
      payload.min_score = threshold;
    }
    $('form-error').hidden = true;
    if (narrow.matches) $('settings').open = false;
    message('user', question);
    const view = message('assistant', '', payload.offline ? 'Поиск' : 'Ответ');
    const pending = node('div', 'pending');
    pending.append(node('span', 'spinner'), node('span', '', payload.offline ? 'Ищем в базе знаний…' : 'Ищем источники и готовим ответ…'));
    view.body.replaceChildren(pending);
    $('question').value = ''; $('counter').textContent = '0 / 2000';
    setBusy(true);
    scrollToMessage(view.article);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 90000);
    try {
      const response = await fetch('/ask', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload), signal: controller.signal,
      });
      $('connection').dataset.status = 'ok';
      $('connection-text').textContent = 'API доступно · localhost';
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(parseError(data, response.status));
      if (!data || !Array.isArray(data.sources)) throw new Error('Сервер вернул неожиданный формат ответа.');
      renderAnswer(view, data);
    } catch (error) {
      if (error instanceof TypeError) {
        $('connection').dataset.status = 'error';
        $('connection-text').textContent = 'Нет соединения с API';
      }
      view.article.classList.add('error');
      view.body.replaceChildren(node('div', 'message-text', error.name === 'AbortError' ?
        'Время ожидания истекло. Сервер мог продолжить обработку запроса.' :
        error instanceof TypeError ? 'Нет соединения с API. Проверьте, запущен ли локальный сервер.' : error.message));
      const restore = node('button', 'return-question', 'Вернуть вопрос в поле ввода');
      restore.type = 'button';
      restore.addEventListener('click', () => {
        $('question').value = question;
        $('counter').textContent = `${question.length} / 2000`;
        $('question').focus();
      });
      view.body.append(restore);
    } finally {
      clearTimeout(timer);
      setBusy(false);
      $('question').focus({preventScroll: true});
    }
  }

  $('question-form').addEventListener('submit', submit);
  $('question').addEventListener('input', () => {
    $('counter').textContent = `${$('question').value.length} / 2000`;
    $('form-error').hidden = true;
  });
  $('question').addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); submit(); }
  });
  $('retriever').addEventListener('change', () => updateControls(true));
  document.querySelectorAll('input[name="mode"]').forEach((input) => input.addEventListener('change', () => updateControls()));
  document.querySelectorAll('[data-question]').forEach((button) => button.addEventListener('click', () => {
    if (busy) return;
    $('question').value = button.dataset.question;
    $('counter').textContent = `${$('question').value.length} / 2000`;
    $('question').focus();
  }));
  $('clear-chat').addEventListener('click', () => {
    if (busy) return;
    $('messages').replaceChildren(); $('welcome').hidden = false;
    $('clear-chat').disabled = true;
    $('question').focus();
  });
  const narrow = window.matchMedia('(max-width: 760px)');
  $('settings').open = !narrow.matches;
  narrow.addEventListener('change', (event) => { $('settings').open = !event.matches; });
  updateControls();
  fetch('/health').then((response) => { if (!response.ok) throw new Error(); return response.json(); }).then((data) => {
    if (data.status !== 'ok') throw new Error();
    $('connection').dataset.status = 'ok'; $('connection-text').textContent = 'API доступно · localhost';
  }).catch(() => {
    $('connection').dataset.status = 'error'; $('connection-text').textContent = 'API недоступно';
  });
})();
