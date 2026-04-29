import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";

const apiBaseUrl = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/+$/, "");
const apiKey = import.meta.env.VITE_API_KEY || "dev-key";
const SESSION_STORAGE_KEY = "hbot_session_id";
const MEMORY_TOGGLE_KEY = "hbot_use_memory";

function getHeaders(includeJson = true) {
  const headers = {};
  if (includeJson) {
    headers["Content-Type"] = "application/json";
  }
  if (apiKey) {
    headers["x-api-key"] = apiKey;
  }
  return headers;
}

function getUrl(path) {
  return `${apiBaseUrl}${path}`;
}

function getAnswerStyleLabel(style) {
  if (style === "concise") return "Кратко";
  if (style === "detailed") return "Подробно";
  return "Обычный";
}

function getOrCreateSessionId() {
  const stored = window.localStorage.getItem(SESSION_STORAGE_KEY);
  if (stored && /^[A-Za-z0-9_-]{16,64}$/.test(stored)) {
    return stored;
  }
  const generated =
    typeof window.crypto?.randomUUID === "function"
      ? window.crypto.randomUUID().replace(/-/g, "")
      : `${Date.now()}_${Math.random().toString(36).slice(2, 14)}`;
  window.localStorage.setItem(SESSION_STORAGE_KEY, generated);
  return generated;
}

const LOADING_STATUS_MESSAGES = [
  "Подготавливаю запрос…",
  "Ищу релевантные источники…",
  "Формирую ответ…",
];

function normalizeMathDelimiters(text) {
  if (!text) {
    return "";
  }
  return text
    .replace(/\\\[\s*([\s\S]*?)\s*\\\]/g, "\n$$\n$1\n$$\n")
    .replace(/\\\(\s*([\s\S]*?)\s*\\\)/g, "$$$1$$");
}

export default function App() {
  const pages = [
    { id: "chat", label: "Чат" },
    { id: "documents", label: "Документы" },
    { id: "upload", label: "Загрузка" },
    { id: "status", label: "Статус" }
  ];

  const [currentPage, setCurrentPage] = useState("chat");
  const [isMenuOpen, setIsMenuOpen] = useState(false);

  const [files, setFiles] = useState([]);
  const [uploadStatus, setUploadStatus] = useState("");
  const [isUploading, setIsUploading] = useState(false);

  const [documents, setDocuments] = useState([]);
  const [documentsError, setDocumentsError] = useState("");
  const [isLoadingDocuments, setIsLoadingDocuments] = useState(false);
  const [isReindexing, setIsReindexing] = useState(false);
  const [reindexStatus, setReindexStatus] = useState("");

  const [question, setQuestion] = useState("");
  const [chatTab, setChatTab] = useState("chat");
  const [chatHistory, setChatHistory] = useState([]);
  const [chatAnswer, setChatAnswer] = useState("");
  const [chatDiagnostics, setChatDiagnostics] = useState(null);
  const [chatError, setChatError] = useState("");
  const [isAsking, setIsAsking] = useState(false);
  const [loadingStatusPhase, setLoadingStatusPhase] = useState(0);
  const [modelStatus, setModelStatus] = useState(null);
  const [modelStatusError, setModelStatusError] = useState("");
  const [isLoadingModelStatus, setIsLoadingModelStatus] = useState(false);
  const [copiedTurnId, setCopiedTurnId] = useState("");
  const [regenerateMode, setRegenerateMode] = useState("detailed");
  const [useWebSearch, setUseWebSearch] = useState(true);
  const [useMemory, setUseMemory] = useState(() => {
    const stored = window.localStorage.getItem(MEMORY_TOGGLE_KEY);
    return stored ? stored === "1" : false;
  });
  const [sessionId] = useState(() => getOrCreateSessionId());
  const chatScrollRef = useRef(null);

  const canUpload = useMemo(() => files.length > 0 && !isUploading, [files, isUploading]);

  useEffect(() => {
    const hash = window.location.hash.replace(/^#/, "");
    if (pages.some((page) => page.id === hash)) {
      setCurrentPage(hash);
    }
  }, []);

  function navigateTo(pageId) {
    setCurrentPage(pageId);
    window.location.hash = pageId;
    setIsMenuOpen(false);
  }

  function handleFileSelection(event) {
    const selected = Array.from(event.target.files || []);
    if (!selected.length) {
      return;
    }
    setFiles((prev) => {
      const seen = new Set(prev.map((file) => `${file.name}::${file.size}::${file.lastModified}`));
      const next = [...prev];
      for (const file of selected) {
        const key = `${file.name}::${file.size}::${file.lastModified}`;
        if (!seen.has(key)) {
          next.push(file);
          seen.add(key);
        }
      }
      return next;
    });
    event.target.value = "";
  }

  function removeSelectedFile(indexToRemove) {
    setFiles((prev) => prev.filter((_, index) => index !== indexToRemove));
  }

  async function loadModelStatus() {
    setIsLoadingModelStatus(true);
    setModelStatusError("");
    try {
      const response = await fetch(getUrl("/models/status"), {
        method: "GET",
        headers: getHeaders(false)
      });
      if (!response.ok) {
        throw new Error(`LLM status failed (${response.status})`);
      }
      const data = await response.json();
      setModelStatus(data);
    } catch (error) {
      setModelStatusError(error.message || "Could not load LLM status.");
    } finally {
      setIsLoadingModelStatus(false);
    }
  }

  useEffect(() => {
    loadModelStatus();
    const timer = setInterval(() => {
      loadModelStatus();
    }, 10000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    if (!chatScrollRef.current || chatTab !== "chat") {
      return;
    }
    chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight;
  }, [chatHistory, isAsking, chatTab]);

  useEffect(() => {
    if (!isAsking) {
      return undefined;
    }
    setLoadingStatusPhase(0);
    const timer = window.setInterval(() => {
      setLoadingStatusPhase((p) => (p + 1) % LOADING_STATUS_MESSAGES.length);
    }, 2200);
    return () => window.clearInterval(timer);
  }, [isAsking]);

  useEffect(() => {
    window.localStorage.setItem(MEMORY_TOGGLE_KEY, useMemory ? "1" : "0");
  }, [useMemory]);

  async function loadDocuments() {
    setIsLoadingDocuments(true);
    setDocumentsError("");
    try {
      const response = await fetch(getUrl("/documents"), {
        method: "GET",
        headers: getHeaders(false)
      });
      if (!response.ok) {
        throw new Error(`Failed to fetch documents (${response.status})`);
      }
      const data = await response.json();
      const list = Array.isArray(data) ? data : data.documents || [];
      setDocuments(list);
    } catch (error) {
      setDocumentsError(error.message || "Could not load documents.");
    } finally {
      setIsLoadingDocuments(false);
    }
  }

  async function handleReindex() {
    setIsReindexing(true);
    setReindexStatus("");
    setDocumentsError("");
    try {
      const response = await fetch(getUrl("/documents/reindex"), {
        method: "POST",
        headers: getHeaders(false)
      });
      if (!response.ok) {
        throw new Error(`Reindex failed (${response.status})`);
      }
      const data = await response.json();
      setReindexStatus(data.message || "Reindex completed.");
      await Promise.all([loadDocuments(), loadModelStatus()]);
    } catch (error) {
      setDocumentsError(error.message || "Could not reindex documents.");
    } finally {
      setIsReindexing(false);
    }
  }

  async function handleUpload(event) {
    event.preventDefault();
    if (!files.length) {
      return;
    }

    setIsUploading(true);
    setUploadStatus("");
    try {
      const formData = new FormData();
      files.forEach((file) => formData.append("files", file));

      const headers = {};
      if (apiKey) {
        headers["x-api-key"] = apiKey;
      }

      const response = await fetch(getUrl("/documents/upload"), {
        method: "POST",
        headers,
        body: formData
      });

      if (!response.ok) {
        throw new Error(`Upload failed (${response.status})`);
      }

      setUploadStatus(`Успешно загружено файлов: ${files.length}.`);
      setFiles([]);
      await loadDocuments();
    } catch (error) {
      setUploadStatus(error.message || "Ошибка загрузки.");
    } finally {
      setIsUploading(false);
    }
  }

  async function askQuestion(questionText, options = {}) {
    const {
      reuseTurnId,
      answerStyle = "detailed",
      useWebSearch: useWebForRequest = true,
      useMemory: useMemoryForRequest = false
    } = options;
    if (!questionText) {
      return;
    }

    setIsAsking(true);
    setChatError("");
    setChatAnswer("");
    setChatDiagnostics(null);
    setQuestion("");

    const turnId = reuseTurnId || `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    if (reuseTurnId) {
      setChatHistory((prev) =>
        prev.map((item) =>
          item.id === reuseTurnId ? { ...item, answer: "", relatedTopics: [], answerStyle } : item
        )
      );
    } else {
      setChatHistory((prev) => [
        ...prev,
        { id: turnId, question: questionText, answer: "", relatedTopics: [], answerStyle }
      ]);
    }

    try {
      const response = await fetch(getUrl("/chat/ask"), {
        method: "POST",
        headers: getHeaders(true),
        body: JSON.stringify({
          question: questionText,
          include_diagnostics: true,
          answer_style: answerStyle,
          use_web_search: useWebForRequest,
          session_id: sessionId,
          use_memory: useMemoryForRequest
        })
      });

      if (!response.ok) {
        throw new Error(`Question failed (${response.status})`);
      }

      const data = await response.json();
      const nextAnswer = data.answer || data.response || "";
      setChatAnswer(nextAnswer);
      const related = data.related_topics || [];
      const nextRelated = Array.isArray(related) ? related : [];
      setChatDiagnostics(data.diagnostics || null);
      setChatHistory((prev) =>
        prev.map((item) =>
          item.id === turnId
            ? {
                ...item,
                answer: nextAnswer || "Ответ не получен.",
                relatedTopics: nextRelated,
                answerStyle
              }
            : item
        )
      );
    } catch (error) {
      const nextError = error.message || "Could not get an answer.";
      setChatError(nextError);
      setChatHistory((prev) =>
        prev.map((item) =>
          item.id === turnId
            ? {
                ...item,
                answer: `Ошибка: ${nextError}`,
                relatedTopics: [],
                answerStyle
              }
            : item
        )
      );
    } finally {
      setIsAsking(false);
    }
  }

  async function handleAsk(event) {
    event.preventDefault();
    await askQuestion(question.trim(), { answerStyle: "detailed", useWebSearch, useMemory });
  }

  async function handleRegenerate() {
    const lastTurn = chatHistory.at(-1);
    if (!lastTurn || isAsking) {
      return;
    }
    await askQuestion(lastTurn.question, {
      reuseTurnId: lastTurn.id,
      answerStyle: regenerateMode,
      useWebSearch,
      useMemory
    });
  }

  async function handleCopyAnswer(turnId, text) {
    if (!text) {
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      setCopiedTurnId(turnId);
      window.setTimeout(() => setCopiedTurnId(""), 1400);
    } catch (error) {
      setChatError("Не удалось скопировать текст в буфер обмена.");
    }
  }

  async function handleQuestionKeyDown(event) {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      await askQuestion(question.trim(), { answerStyle: "detailed", useWebSearch, useMemory });
      return;
    }
    if (event.key === "ArrowUp" && !question.trim() && chatHistory.length > 0) {
      event.preventDefault();
      setQuestion(chatHistory.at(-1)?.question || "");
    }
  }

  return (
    <div className="app">
      <header className="topbar">
        <button
          type="button"
          className="hamburger"
          aria-label="Открыть меню навигации"
          onClick={() => setIsMenuOpen((prev) => !prev)}
        >
          ☰
        </button>
        <div>
          <h1>HBot</h1>
          <p>Интерфейс чата с навигацией по разделам.</p>
        </div>
      </header>

      <div className={`menu-overlay ${isMenuOpen ? "open" : ""}`} onClick={() => setIsMenuOpen(false)} />
      <aside className={`side-menu ${isMenuOpen ? "open" : ""}`}>
        <h2>Навигация</h2>
        <nav>
          {pages.map((page) => (
            <button
              key={page.id}
              type="button"
              className={`menu-link ${currentPage === page.id ? "active" : ""}`}
              onClick={() => navigateTo(page.id)}
            >
              {page.label}
            </button>
          ))}
        </nav>
      </aside>

      <main className="layout">
        {currentPage === "chat" && (
          <section className="panel">
            <h2>Чат</h2>
            <div className="tab-row">
              <button
                type="button"
                className={`tab-btn ${chatTab === "chat" ? "active" : ""}`}
                onClick={() => setChatTab("chat")}
              >
                Чат
              </button>
              <button
                type="button"
                className={`tab-btn ${chatTab === "pipeline" ? "active" : ""}`}
                onClick={() => setChatTab("pipeline")}
              >
                Пайплайн
              </button>
            </div>
            {chatTab === "pipeline" && (
              <form onSubmit={handleAsk}>
                <textarea
                  rows={4}
                  placeholder="Задайте вопрос..."
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={handleQuestionKeyDown}
                />
                {modelStatus?.web_enrichment_enabled && (
                  <div className="web-search-row">
                    <button
                      type="button"
                      className={`web-toggle${useWebSearch ? " web-toggle-on" : " web-toggle-off"}`}
                      onClick={() => setUseWebSearch((v) => !v)}
                      disabled={isAsking}
                      aria-pressed={useWebSearch}
                    >
                      Поиск в Web
                    </button>
                    <button
                      type="button"
                      className={`web-toggle${useMemory ? " web-toggle-on" : " web-toggle-off"}`}
                      onClick={() => setUseMemory((v) => !v)}
                      disabled={isAsking}
                      aria-pressed={useMemory}
                    >
                      Память
                    </button>
                  </div>
                )}
                <button type="submit" disabled={isAsking || !question.trim()}>
                  {isAsking ? "Отправка..." : "Спросить"}
                </button>
              </form>
            )}

            {chatError && <p className="error">{chatError}</p>}
            {chatTab === "chat" && (
              <div className="chat-shell">
                <div className="chat-messages" ref={chatScrollRef}>
                  {chatHistory.map((turn) => {
                    const isActiveLoading =
                      isAsking &&
                      !turn.answer &&
                      turn.id === chatHistory.at(-1)?.id;
                    return (
                    <div key={turn.id} className="chat-turn">
                      <div className="message-row user">
                        <span className="avatar user">Y</span>
                        <div className="message-bubble">
                          <div className="message-head">
                            <div className="message-label">You</div>
                            <button
                              type="button"
                              className="mini-action"
                              onClick={() => handleCopyAnswer(`${turn.id}-q`, turn.question)}
                            >
                              {copiedTurnId === `${turn.id}-q` ? "Скопировано" : "Копировать"}
                            </button>
                          </div>
                          <div className="message-content">
                            <p>{turn.question}</p>
                          </div>
                        </div>
                      </div>
                      <div className="message-row assistant">
                        <span className="avatar assistant">H</span>
                        <div className={`message-bubble${isActiveLoading ? " loading" : ""}`}>
                          <div className="message-head">
                            <div className="message-label">
                              HBot <span className="style-badge">{getAnswerStyleLabel(turn.answerStyle)}</span>
                            </div>
                            {!!turn.answer && (
                              <button
                                type="button"
                                className="mini-action"
                                onClick={() => handleCopyAnswer(turn.id, turn.answer)}
                              >
                                {copiedTurnId === turn.id ? "Скопировано" : "Копировать"}
                              </button>
                            )}
                          </div>
                          <div className="message-content markdown-content">
                            {turn.answer ? (
                              <ReactMarkdown
                                remarkPlugins={[remarkGfm, remarkMath]}
                                rehypePlugins={[rehypeKatex]}
                                components={{
                                  a: ({ ...props }) => (
                                    <a {...props} target="_blank" rel="noopener noreferrer" />
                                  )
                                }}
                              >
                                {normalizeMathDelimiters(turn.answer)}
                              </ReactMarkdown>
                            ) : isActiveLoading ? (
                              <div className="assistant-loading" role="status" aria-live="polite">
                                <span className="spinner" aria-hidden="true" />
                                <p>{LOADING_STATUS_MESSAGES[loadingStatusPhase % LOADING_STATUS_MESSAGES.length]}</p>
                              </div>
                            ) : null}
                          </div>
                          {turn.relatedTopics.length > 0 && (
                            <div className="topic-pills">
                              {turn.relatedTopics.map((topic, index) => (
                                <span key={`${turn.id}-${index}`} className="topic-pill">
                                  {topic}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>
                      </div>
                    </div>
                    );
                  })}
                </div>

                <form className="chat-composer" onSubmit={handleAsk}>
                  <textarea
                    rows={3}
                    placeholder="Введите вопрос..."
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    onKeyDown={handleQuestionKeyDown}
                  />
                  {modelStatus?.web_enrichment_enabled && (
                    <div className="web-search-row">
                      <button
                        type="button"
                        className={`web-toggle${useWebSearch ? " web-toggle-on" : " web-toggle-off"}`}
                        onClick={() => setUseWebSearch((v) => !v)}
                        disabled={isAsking}
                        aria-pressed={useWebSearch}
                      >
                        Поиск в Web
                      </button>
                      <button
                        type="button"
                        className={`web-toggle${useMemory ? " web-toggle-on" : " web-toggle-off"}`}
                        onClick={() => setUseMemory((v) => !v)}
                        disabled={isAsking}
                        aria-pressed={useMemory}
                      >
                        Память
                      </button>
                    </div>
                  )}
                  <div className="composer-actions">
                    <select
                      className="regen-mode"
                      value={regenerateMode}
                      onChange={(e) => setRegenerateMode(e.target.value)}
                      disabled={isAsking}
                    >
                      <option value="detailed">Режим: Подробно</option>
                      <option value="normal">Режим: Обычный</option>
                      <option value="concise">Режим: Кратко</option>
                    </select>
                    <button type="button" className="ghost-btn" onClick={handleRegenerate} disabled={isAsking || chatHistory.length === 0}>
                      Перегенерировать
                    </button>
                    <button type="submit" disabled={isAsking || !question.trim()}>
                      {isAsking ? "Думаю..." : "Отправить"}
                    </button>
                  </div>
                </form>
              </div>
            )}
            {chatTab === "pipeline" && (
              <div className="pipeline">
                {!chatDiagnostics && <p className="status">Сначала отправьте вопрос в чате.</p>}
                {chatDiagnostics && (
                  <>
                    <div className="stage">
                      <h3>Этап 1: Вход</h3>
                      <p><strong>Вопрос:</strong> {chatDiagnostics.question || question}</p>
                    </div>
                    <div className="stage">
                      <h3>Этап 2: Retrieval</h3>
                      <p>
                        <strong>Web enabled:</strong> {chatDiagnostics.web_enrichment_enabled ? "yes" : "no"}
                        {" | "}
                        <strong>Web search used:</strong> {chatDiagnostics.web_search_used ? "yes" : "no"}
                        {" | "}
                        <strong>Local found:</strong> {chatDiagnostics.retrieval?.local_found_count ?? 0}
                        {" | "}
                        <strong>Web found:</strong> {chatDiagnostics.retrieval?.web_found_count ?? 0}
                        {" | "}
                        <strong>Combined:</strong> {chatDiagnostics.retrieval?.combined_count ?? 0}
                      </p>
                      <p>
                        <strong>Reserved web slots:</strong> {chatDiagnostics.retrieval?.web_reserved_slots ?? 0}
                        {" / "}
                        <strong>Used:</strong> {chatDiagnostics.retrieval?.web_used_slots ?? 0}
                      </p>
                      <p>
                        <strong>Retrieved candidates:</strong> {chatDiagnostics.retrieval?.retrieved_candidates_count ?? 0}
                        {" | "}
                        <strong>Reranked top-k:</strong> {chatDiagnostics.retrieval?.reranked_top_k ?? 0}
                      </p>
                      <p>
                        <strong>Confidence threshold:</strong> {chatDiagnostics.retrieval?.web_confidence_threshold ?? 0}
                        {" | "}
                        <strong>Dropped by confidence:</strong> {chatDiagnostics.retrieval?.web_candidates_dropped_by_confidence ?? 0}
                      </p>
                      {chatDiagnostics.retrieval?.web_error && (
                        <p className="error">Web error: {chatDiagnostics.retrieval.web_error}</p>
                      )}
                    </div>
                    <div className="stage">
                      <h3>Этап 3: Что найдено в Web</h3>
                      <h4>Статус провайдеров поиска</h4>
                      <ul className="doc-list">
                        {(chatDiagnostics.web_search_providers || []).length === 0 && <li>Нет данных.</li>}
                        {(chatDiagnostics.web_search_providers || []).map((item, index) => (
                          <li key={`provider-${item.name || index}`}>
                            <strong>{item.name || "неизвестно"}</strong>
                            {" - ok: "}
                            <strong>{item.ok ? "yes" : "no"}</strong>
                            {" | count: "}
                            <strong>{item.count ?? 0}</strong>
                            {item.error ? (
                              <>
                                {" | error: "}
                                <span className="mono">{item.error}</span>
                              </>
                            ) : null}
                          </li>
                        ))}
                      </ul>
                      <h4>Текст выдачи поисковика</h4>
                      <pre className="json-block">
                        {chatDiagnostics.web_search_text || "Пусто"}
                      </pre>
                      <ul className="doc-list">
                        {(chatDiagnostics.web_found || []).length === 0 && <li>Web документы не найдены.</li>}
                        {(chatDiagnostics.web_found || []).map((item, index) => (
                          <li key={`${item.url || "web"}-${index}`}>
                            <strong>{item.title || "Untitled"}</strong>
                            {" "}
                            <small>({item.url || "no-url"})</small>
                            {" - mixed: "}
                            <strong>{item.mixed_into_context ? "yes" : "no"}</strong>
                            <div className="mono">{item.content_preview || ""}</div>
                          </li>
                        ))}
                      </ul>
                    </div>
                    <div className="stage">
                      <h3>Этап 3.1: До / После дистилляции</h3>
                      <ul className="doc-list">
                        {(chatDiagnostics.web_distill_results || []).length === 0 && <li>Данных нет.</li>}
                        {(chatDiagnostics.web_distill_results || []).map((item, index) => (
                          <li key={`distill-${item.url || index}`}>
                            <strong>{item.title || "Untitled"}</strong>
                            {" "}
                            <small>({item.url || "no-url"})</small>
                            {" - distilled: "}
                            <strong>{item.distilled ? "yes" : "no"}</strong>
                            <div className="two-col">
                              <div>
                                <h4>До</h4>
                                <div className="mono">{item.before || ""}</div>
                              </div>
                              <div>
                                <h4>После</h4>
                                <div className="mono">{item.after || ""}</div>
                              </div>
                            </div>
                          </li>
                        ))}
                      </ul>
                    </div>
                    <div className="stage">
                      <h3>Этап 4: Финальный контекст для LLM</h3>
                      <ul className="doc-list">
                        {(chatDiagnostics.mixed_context || []).length === 0 && <li>Контекст пуст.</li>}
                        {(chatDiagnostics.mixed_context || []).map((item, index) => (
                          <li key={`ctx-${index}`}>
                            <strong>#{item.slot}</strong>
                            {" "}
                            <small>({item.type})</small>
                            <div className="mono">{item.preview || ""}</div>
                          </li>
                        ))}
                      </ul>
                    </div>
                    <div className="stage">
                      <h3>Этап 5: Тайминги</h3>
                      <pre className="json-block">
                        {JSON.stringify(chatDiagnostics.timings_ms || {}, null, 2)}
                      </pre>
                    </div>
                    <div className="stage">
                      <h3>Этап 6: Итоговый ответ</h3>
                      <p>
                        <strong>LLM executed:</strong> {chatDiagnostics.llm?.executed ? "yes" : "no"}
                        {" | "}
                        <strong>Model:</strong> {chatDiagnostics.llm?.model || "неизвестно"}
                        {" | "}
                        <strong>Answer chars:</strong> {chatDiagnostics.llm?.answer_chars ?? 0}
                      </p>
                      <p>
                        <strong>Endpoint:</strong> {chatDiagnostics.llm?.endpoint || "неизвестно"}
                        {" | "}
                        <strong>Fallback suspected:</strong> {chatDiagnostics.llm?.fallback_suspected ? "yes" : "no"}
                        {" | "}
                        <strong>Has citations:</strong> {chatDiagnostics.llm?.answer_has_citations ? "yes" : "no"}
                      </p>
                      <p>{chatAnswer || chatHistory.at(-1)?.answer || "Ответ еще не сформирован."}</p>
                    </div>
                    <div className="stage">
                      <h3>Raw diagnostics JSON</h3>
                      <pre className="json-block">
                        {JSON.stringify(chatDiagnostics, null, 2)}
                      </pre>
                    </div>
                  </>
                )}
              </div>
            )}
          </section>
        )}

        {currentPage === "documents" && (
          <section className="panel">
            <div className="panel-header">
              <h2>Документы</h2>
              <div className="panel-actions">
                <button type="button" onClick={handleReindex} disabled={isReindexing}>
                  {isReindexing ? "Переиндексация..." : "Переиндексировать"}
                </button>
                <button type="button" onClick={loadDocuments} disabled={isLoadingDocuments}>
                  {isLoadingDocuments ? "Обновление..." : "Обновить"}
                </button>
              </div>
            </div>
            {documentsError && <p className="error">{documentsError}</p>}
            {reindexStatus && <p className="status">{reindexStatus}</p>}
            <ul className="doc-list">
              {documents.length === 0 && <li>Документы не загружены.</li>}
              {documents.map((doc, index) => (
                <li key={doc.id || doc.name || index}>
                  <strong>{doc.name || doc.filename || `Document ${index + 1}`}</strong>
                  {" "}
                  <small>({doc.original_filename || "unnamed"})</small>
                  {" - "}
                  <span>{doc.status || "неизвестно"}</span>
                </li>
              ))}
            </ul>
          </section>
        )}

        {currentPage === "upload" && (
          <section className="panel">
            <h2>Загрузка документов</h2>
            <form onSubmit={handleUpload}>
              <input
                type="file"
                accept=".txt,.md,text/plain,text/markdown"
                multiple
                onChange={handleFileSelection}
              />
              {files.length > 0 && (
                <div className="selected-files">
                  <div className="panel-header">
                    <strong>Selected files: {files.length}</strong>
                    <button type="button" onClick={() => setFiles([])} disabled={isUploading}>
                      Очистить все
                    </button>
                  </div>
                  <ul className="doc-list">
                    {files.map((file, index) => (
                      <li key={`${file.name}-${file.size}-${file.lastModified}`}>
                        <strong>{file.name}</strong> <small>({Math.max(1, Math.round(file.size / 1024))} KB)</small>
                        {" "}
                        <button type="button" onClick={() => removeSelectedFile(index)} disabled={isUploading}>
                          Удалить
                        </button>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              <button type="submit" disabled={!canUpload}>
                {isUploading ? "Загрузка..." : "Загрузить"}
              </button>
            </form>
            {uploadStatus && <p className="status">{uploadStatus}</p>}
          </section>
        )}

        {currentPage === "status" && (
          <section className="panel">
            <div className="panel-header">
              <h2>Статус LLM</h2>
              <button type="button" onClick={loadModelStatus} disabled={isLoadingModelStatus}>
                {isLoadingModelStatus ? "Проверка..." : "Проверить"}
              </button>
            </div>
            {modelStatusError && <p className="error">{modelStatusError}</p>}
            <p className="status">
              Готовность: {modelStatus?.index_ready ? "да" : "нет"}
              {" | "}
              Модель: {modelStatus?.model_name || "неизвестно"}
            </p>
            {modelStatus?.last_error && <p className="error">Последняя ошибка: {modelStatus.last_error}</p>}
          </section>
        )}
      </main>
    </div>
  );
}
