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

export default function Home() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState<ApiStatus>("checking");
  const [apiInfo, setApiInfo] = useState<HealthResponse | null>(null);
  const [conversationId, setConversationId] = useState<string>(() => newId());
  const bottomRef = useRef<HTMLDivElement>(null);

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
          body: JSON.stringify({ message, conversation_id: conversationId }),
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
    [loading, conversationId],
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

  return (
    <main className="page">
      <div className="shell">
        <header className="header">
          <div className="logo" aria-hidden="true">??</div>
          <div>
            <h1>{topicName ? `${topicName} Chatbot` : "Simple AI Chatbot"}</h1>
            <p>
              {topicName
                ? `Local intent detection ? natural AI replies ? focused on ${topicName}`
                : "Local intent detection ? natural AI replies ? conversation memory"}
            </p>
          </div>
          <div className={`status ${status}`} role="status">
            <span className="dot" aria-hidden="true" />
            {status === "checking"
              ? "Checking API?"
              : status === "online"
                ? "API online"
                : "API offline"}
          </div>
        </header>

        <section className="chat-card" aria-label="Chat conversation">
          <div className="messages" aria-live="polite" aria-atomic="false">
            {messages.length === 0 && !loading ? (
              <div className="empty">
                <h2>{topicName ? `Ask about ${topicName}` : "Ask me something"}</h2>
                <p>
                  {topicName
                    ? `Ask naturally. I match your question locally, use verified ${topicName.toLowerCase()} notes, and can phrase a friendly reply when AI is configured.`
                    : "Ask naturally. I find the topic locally, use AI to phrase a friendly reply when configured, and remember our conversation."}
                </p>
                <div className="suggestions">
                  {suggestions.map((suggestion) => (
                    <button
                      key={suggestion}
                      type="button"
                      onClick={() => sendMessage(suggestion)}
                      disabled={loading}
                    >
                      {suggestion}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((message) => (
                <div key={message.id} className={`row ${message.role}`}>
                  <div className={`bubble${message.error ? " error" : ""}`}>
                    {message.content}
                    {message.intent && (
                      <div className="meta">
                        {message.source && (
                          <span
                            className={`badge ${message.source === "llm" ? "ai" : "local"}`}
                            title={
                              message.source === "llm"
                                ? "Phrased by Claude/OpenAI using the verified knowledge"
                                : "Local template reply (no AI provider configured)"
                            }
                          >
                            {message.source === "llm" ? "AI reply" : "knowledge base"}
                          </span>
                        )}
                        <span
                          className={`badge${message.matched ? "" : " fallback"}`}
                          title="Intent chosen by the highest cosine similarity"
                        >
                          intent: {message.intent}
                        </span>
                        <span className="badge">
                          score: {message.confidence?.toFixed(3)}
                        </span>
                      </div>
                    )}
                  </div>
                </div>
              ))
            )}

            {loading && (
              <div className="row assistant">
                <div className="bubble">
                  <span className="typing" aria-label="Bot is typing">
                    <i /><i /><i />
                  </span>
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
            <input
              id="chat-input"
              value={input}
              onChange={(event) => setInput(event.target.value)}
              placeholder="Ask me anything…"
              autoComplete="off"
              disabled={loading}
            />
            <button className="send" type="submit" disabled={loading || !input.trim()}>
              Send
            </button>
          </form>
        </section>

        <div className="footer">
          <div className="footer-info">
            <span>
              {apiInfo
                ? `${apiInfo.pattern_count} patterns · ${apiInfo.intents.length} intents · edit intents.json or data/*.csv to teach me more`
                : "Loading dataset info…"}
            </span>
            <span>
              {apiInfo
                ? apiInfo.llm.enabled
                  ? `AI replies: ${apiInfo.llm.provider} (${apiInfo.llm.model})`
                  : `AI replies: off — ${apiInfo.llm.reason ?? "not configured"}`
                : "Checking AI provider…"}
            </span>
          </div>
          <button
            className="clear"
            type="button"
            onClick={() => void clearChat()}
            disabled={messages.length === 0}
          >
            Clear chat
          </button>
        </div>
      </div>
    </main>
  );
}
