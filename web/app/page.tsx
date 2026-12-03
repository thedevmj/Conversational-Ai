"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { ChatMessage, ChatResponse, HealthResponse } from "@/lib/types";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const DEFAULT_SUGGESTIONS = [
  "What are your features?",
  "What can you do?",
  "How does this chatbot work?",
  "What are your hours?",
  "Tell me a joke",
];

const MARINE_SUGGESTIONS = [
  "What is marine life?",
  "How do coral reefs work?",
  "Why do some sea creatures glow?",
  "How do whales use echolocation?",
  "What threatens marine life?",
  "How can we protect the ocean?",
];

type ApiStatus = "checking" | "online" | "offline";

function newId(): string {
  return typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random()}`;
}

const STORAGE_KEY = "hybrid-chatbot-state-v1";

export default function Home() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState<ApiStatus>("checking");
  const [apiInfo, setApiInfo] = useState<HealthResponse | null>(null);
  const [conversationId, setConversationId] = useState<string>(() => newId());
  const [useAi, setUseAi] = useState(true);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw) as { conversationId?: string; messages?: ChatMessage[]; useAi?: boolean };
      if (parsed.conversationId) setConversationId(parsed.conversationId);
      if (Array.isArray(parsed.messages)) setMessages(parsed.messages.slice(-50));
      if (typeof parsed.useAi === "boolean") setUseAi(parsed.useAi);
    } catch {
      // Ignore invalid local state.
    }
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ conversationId, messages: messages.slice(-50), useAi }));
    } catch {
      // Ignore storage quota/privacy errors.
    }
  }, [conversationId, messages, useAi]);

  useEffect(() => {
    fetch(`${API_URL}/health`)
      .then((res) => {
        if (!res.ok) throw new Error("bad response");
        return res.json() as Promise<HealthResponse>;
      })
      .then((data) => {
        setApiInfo(data);
        setStatus("online");
      })
      .catch(() => setStatus("offline"));
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const sendMessage = useCallback(
    async (text: string) => {
      const message = text.trim();
      if (!message || loading) return;

      setMessages((prev) => [
        ...prev,
        { id: newId(), role: "user", content: message },
      ]);
      setInput("");
      setLoading(true);

      try {
        const response = await fetch(`${API_URL}/chat`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message, conversation_id: conversationId, use_ai: useAi }),
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);

        const data: ChatResponse = await response.json();
        setMessages((prev) => [
          ...prev,
          {
            id: newId(),
            role: "assistant",
            content: data.response,
            intent: data.intent,
            confidence: data.confidence,
            matched: data.matched,
            source: data.source,
            matchReason: data.match_reason,
            suggestions: data.suggestions,
            verifiedNote: data.verified_note,
          },
        ]);
        setStatus("online");
      } catch {
        setMessages((prev) => [
          ...prev,
          {
            id: newId(),
            role: "assistant",
            error: true,
            content:
              "I couldn't reach the Python API. Start it with: python -m uvicorn api:app --reload --port 8000",
          },
        ]);
        setStatus("offline");
      } finally {
        setLoading(false);
      }
    },
    [loading, conversationId, useAi],
  );

  const clearChat = useCallback(async () => {
    try {
      await fetch(`${API_URL}/conversations/${conversationId}`, {
        method: "DELETE",
      });
    } catch {
      // Clearing local messages still works if the API is offline.
    }
    setMessages([]);
    setConversationId(newId());
  }, [conversationId]);

  const topicName = apiInfo?.topic_name ?? apiInfo?.llm.topic_name ?? null;
  const suggestions =
    topicName?.toLowerCase().includes("marine") ? MARINE_SUGGESTIONS : DEFAULT_SUGGESTIONS;

  const statusLabel =
    status === "checking" ? "Checking API?" : status === "online" ? "API online" : "API offline";

  return (
    <main className="page">
      <div className="ambient ambient-a" aria-hidden="true" />
      <div className="ambient ambient-b" aria-hidden="true" />
      <div className="shell">
        <header className="hero">
          <div className="hero-main">
            <div className="logo" aria-hidden="true">??</div>
            <div>
              <p className="eyebrow">Hybrid AI Assistant</p>
              <h1>{topicName ? `${topicName} Chatbot` : "Simple AI Chatbot"}</h1>
              <p className="hero-copy">
                {topicName
                  ? `Grounded ${topicName.toLowerCase()} answers with local intent matching, verified notes, and optional AI phrasing.`
                  : "Grounded answers with local intent matching, verified notes, and optional AI phrasing."}
              </p>
            </div>
          </div>
          <div className="hero-side">
            <div className={`status-pill ${status}`} role="status">
              <span className="dot" aria-hidden="true" />
              {statusLabel}
            </div>
            <div className="stat-grid" aria-label="System status">
              <div className="stat-card"><span className="stat-label">Topic</span><span className="stat-value">{topicName ?? "General"}</span></div>
              <div className="stat-card"><span className="stat-label">Knowledge</span><span className="stat-value">{apiInfo ? `${apiInfo.pattern_count}` : "?"}</span></div>
              <div className="stat-card"><span className="stat-label">Mode</span><span className="stat-value">{apiInfo?.llm.enabled ? apiInfo.llm.provider : "Local"}</span></div>
            </div>
          </div>
        </header>

        <section className="chat-card" aria-label="Chat conversation">
          <div className="chat-toolbar">
            <div>
              <p className="toolbar-title">Conversation</p>
              <p className="toolbar-subtitle">{useAi ? "AI phrasing enabled" : "Local knowledge-base mode"} ? {messages.length} messages</p>
            </div>
            <div className="toolbar-actions">
              <label className="ai-toggle">
                <input type="checkbox" checked={useAi} onChange={(e) => setUseAi(e.target.checked)} />
                <span>AI phrasing</span>
              </label>
              <button className="ghost-btn" type="button" onClick={() => void clearChat()} disabled={messages.length === 0}>Clear</button>
            </div>
          </div>
          <div className="messages" aria-live="polite" aria-atomic="false">
            {messages.length === 0 && !loading ? (
              <div className="empty">
                <div className="empty-icon" aria-hidden="true">?</div>
                <p className="eyebrow">Start a conversation</p>
                <h2>{topicName ? `Ask about ${topicName}` : "Ask me something"}</h2>
                <p className="empty-copy">
                  {topicName
                    ? `Ask naturally. I match your question locally, use verified ${topicName.toLowerCase()} notes, and can phrase a friendly reply when AI is configured.`
                    : "Ask naturally. I find the topic locally, use AI to phrase a friendly reply when configured, and remember our conversation."}
                </p>
                <div className="suggestions">
                  {suggestions.map((suggestion) => (
                    <button
                      key={suggestion}
                      type="button"
                      className="suggestion-chip"
                      onClick={() => void sendMessage(suggestion)}
                      disabled={loading}
                    >
                      <span>{suggestion}</span>
                      <span aria-hidden="true">?</span>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((message) => (
                <div key={message.id} className={`row ${message.role}`}>
                  {message.role === "assistant" && <div className="avatar" aria-hidden="true">AI</div>}
                  <div className={`bubble${message.error ? " error" : ""}`}>
                    <div className="bubble-content">{message.content}</div>
                    {message.intent && (
                      <div className="meta">
                        {message.source && (
                          <span className={`badge ${message.source === "llm" ? "ai" : "local"}`}>
                            {message.source === "llm" ? "AI reply" : "Knowledge base"}
                          </span>
                        )}
                        <span className={`badge${message.matched ? "" : " fallback"}`}>intent: {message.intent}</span>
                        <span className="badge">score: {message.confidence?.toFixed(3)}</span>
                        {message.matchReason && message.matchReason !== "matched" && (
                          <span className="badge fallback">reason: {message.matchReason}</span>
                        )}
                      </div>
                    )}
                    {message.role === "assistant" && message.suggestions && message.suggestions.length > 0 && (
                      <div className="suggestions inline-suggestions">
                        {message.suggestions.map((suggestion) => (
                          <button
                            key={`${message.id}-${suggestion}`}
                            type="button"
                            className="suggestion-chip"
                            onClick={() => void sendMessage(suggestion)}
                            disabled={loading}
                          >
                            <span>{suggestion}</span><span aria-hidden="true">?</span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              ))
            )}

            {loading && (
              <div className="row assistant">
                <div className="avatar" aria-hidden="true">AI</div>
                <div className="bubble typing-bubble">
                  <span className="typing" aria-label="Bot is typing"><i /><i /><i /></span>
                  <span className="typing-text">Thinking?</span>
                </div>
              </div>
            )}
            <div ref={bottomRef} />
          </div>

          <form
            className="composer"
            onSubmit={(event) => {
              event.preventDefault();
              void sendMessage(input);
            }}
          >
            <label htmlFor="chat-input" className="sr-only">Your message</label>
            <div className="composer-shell">
              <input
                id="chat-input"
                value={input}
                onChange={(event) => setInput(event.target.value)}
                placeholder={topicName ? `Ask about ${topicName.toLowerCase()}?` : "Ask me anything?"}
                autoComplete="off"
                disabled={loading}
              />
              <button className="send" type="submit" disabled={loading || !input.trim()} aria-label="Send message">
                <span>Send</span>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M5 12h14m0 0-6-6m6 6-6 6" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/></svg>
              </button>
            </div>
            <div className="composer-meta">
              <span>{apiInfo ? `${apiInfo.pattern_count} patterns ? ${apiInfo.intents.length} intents` : "Loading knowledge base?"}</span>
              <span>{apiInfo?.llm.enabled ? `AI: ${apiInfo.llm.provider}/${apiInfo.llm.model}` : apiInfo ? `AI off: ${apiInfo.llm.reason ?? "not configured"}` : "Checking provider?"}</span>
            </div>
          </form>
        </section>
      </div>
    </main>
  );
}
