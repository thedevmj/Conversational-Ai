"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import Link from "next/link";
import {
  ArrowUp,
  Check,
  ChevronDown,
  Copy,
  Database,
  Globe,
  Menu,
  MessageSquare,
  Mic,
  Plus,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
  Waves,
  X,
  Zap,
} from "lucide-react";
import type { Session } from "@supabase/supabase-js";
import CrystalizedBall from "@/components/CrystalizedBall";
import HoloMosaic from "@/components/HoloMosaic";
import { getSupabase, hasSupabaseConfig } from "@/lib/supabase";
import type { ChatMessage, ChatResponse, ConversationSummary, HealthResponse, KnowledgeDocument } from "@/lib/types";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type ApiStatus = "checking" | "online" | "offline";

type Prompt = { title: string; desc: string; prompt: string };

const DEFAULT_PROMPTS: Prompt[] = [
  {
    title: "Explain a concept",
    desc: "Simple step-by-step answer",
    prompt: "Explain SQL joins in simple terms with an example.",
  },
  {
    title: "Summarize a document",
    desc: "Use your uploaded knowledge",
    prompt: "Summarize the main points from the document I uploaded.",
  },
  {
    title: "Compare two ideas",
    desc: "Clear differences and tradeoffs",
    prompt: "What is the difference between SQL and NoSQL?",
  },
  {
    title: "Explain code or a query",
    desc: "Step-by-step walkthrough",
    prompt:
      "Explain this query step by step:\n\n```sql\nSELECT c.name, COUNT(*) AS orders\nFROM customers c\nJOIN orders o ON o.customer_id = c.id\nWHERE o.status = 'paid'\nGROUP BY c.name\nORDER BY orders DESC\nLIMIT 5;\n```",
  },
];

const PROMPT_ICONS = [Waves, Sparkles, Globe, ShieldCheck];

function newId(): string {
  return typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random()}`;
}

type SpeechAlternative = { transcript: string; confidence: number };
type SpeechResult = {
  readonly length: number;
  readonly isFinal: boolean;
  [index: number]: SpeechAlternative;
};
type SpeechResultList = {
  readonly length: number;
  [index: number]: SpeechResult;
};
type SpeechRecognitionEventLike = {
  resultIndex: number;
  results: SpeechResultList;
};
interface SpeechRecognitionLike extends EventTarget {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  maxAlternatives: number;
  start: () => void;
  stop: () => void;
  abort: () => void;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
  onstart: (() => void) | null;
}
type SpeechRecognitionConstructor = new () => SpeechRecognitionLike;

type SpeechWindow = Window & {
  SpeechRecognition?: SpeechRecognitionConstructor;
  webkitSpeechRecognition?: SpeechRecognitionConstructor;
};

function getSpeechRecognition(): SpeechRecognitionConstructor | null {
  if (typeof window === "undefined") return null;
  const speechWindow = window as SpeechWindow;
  return speechWindow.SpeechRecognition ?? speechWindow.webkitSpeechRecognition ?? null;
}

function stripForSpeech(text: string): string {
  return text
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/\[(.*?)\]\((.*?)\)/g, "$1")
    .replace(/[`#>*_]/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function splitForSpeech(text: string): string[] {
  const clean = stripForSpeech(text);
  if (!clean) return [];
  const parts = clean
    .split(/(?<=[.!?])\s+|\n+/)
    .map((part) => part.trim())
    .filter(Boolean);
  const chunks: string[] = [];
  let current = "";
  for (const part of parts) {
    const next = current ? `${current} ${part}` : part;
    if (next.length > 220 && current) {
      chunks.push(current);
      current = part;
    } else {
      current = next;
    }
  }
  if (current) chunks.push(current);
  return chunks.length > 0 ? chunks : [clean];
}

function renderInline(text: string): ReactNode[] {
  return text
    .split(/(\*\*[^*]+\*\*|`[^`]+`)/g)
    .filter((part) => part.length > 0)
    .map((part, index) => {
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        return <strong key={index}>{part.slice(2, -2)}</strong>;
      }
      if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
        return (
          <code key={index} className="inline-code">
            {part.slice(1, -1)}
          </code>
        );
      }
      return <span key={index}>{part}</span>;
    });
}

function RichText({ text }: { text: string }) {
  const blocks = text.split(/```/);
  return (
    <>
      {blocks.map((block, blockIndex) => {
        if (blockIndex % 2 === 1) {
          const newline = block.indexOf("\n");
          const firstLine = (newline === -1 ? block : block.slice(0, newline)).trim();
          const language = /^[a-zA-Z0-9_+-]{1,20}$/.test(firstLine) ? firstLine : "";
          const code =
            newline === -1
              ? firstLine
              : block.slice(newline + 1).replace(/\r?\n$/, "");
          return (
            <div className="code-block" key={`code-${blockIndex}`}>
              {language && <span className="code-lang">{language}</span>}
              <pre>
                <code>{code}</code>
              </pre>
            </div>
          );
        }

        const lines = block.split("\n");
        return (
          <span key={`text-${blockIndex}`}>
            {lines.map((line, index) => (
              <span key={index}>
                {renderInline(line)}
                {index < lines.length - 1 ? <br /> : null}
              </span>
            ))}
          </span>
        );
      })}
    </>
  );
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
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [voiceSupported, setVoiceSupported] = useState(false);
  const [ttsSupported, setTtsSupported] = useState(false);
  const [listening, setListening] = useState(false);
  const [speakReplies, setSpeakReplies] = useState(true);
  const [speaking, setSpeaking] = useState(false);
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [availableVoices, setAvailableVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [selectedVoiceURI, setSelectedVoiceURI] = useState("");
  const [voiceRate, setVoiceRate] = useState(1);
  const [voicePitch, setVoicePitch] = useState(1);
  const [session, setSession] = useState<Session | null>(null);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [uploadBusy, setUploadBusy] = useState(false);
  const [uploadMsg, setUploadMsg] = useState<string | null>(null);
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([]);
  const [docBusyId, setDocBusyId] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const finalTranscriptRef = useRef("");
  const hadVoiceErrorRef = useRef(false);
  const speakRepliesRef = useRef(false);
  const voiceOriginRef = useRef(false);
  const utteranceQueueRef = useRef<SpeechSynthesisUtterance[]>([]);
  const sendMessageRef = useRef<(text: string, options?: { fromVoice?: boolean }) => void>(() => {});

  useEffect(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw) as {
        conversationId?: string;
        messages?: ChatMessage[];
        useAi?: boolean;
        speakReplies?: boolean;
      };
      if (parsed.conversationId) setConversationId(parsed.conversationId);
      if (Array.isArray(parsed.messages)) setMessages(parsed.messages.slice(-50));
      if (typeof parsed.useAi === "boolean") setUseAi(parsed.useAi);
      if (typeof parsed.speakReplies === "boolean") setSpeakReplies(parsed.speakReplies);
      if (typeof (parsed as any).selectedVoiceURI === "string") setSelectedVoiceURI((parsed as any).selectedVoiceURI);
      if (typeof (parsed as any).voiceRate === "number") setVoiceRate(Math.min(1.5, Math.max(0.7, (parsed as any).voiceRate)));
      if (typeof (parsed as any).voicePitch === "number") setVoicePitch(Math.min(1.5, Math.max(0.7, (parsed as any).voicePitch)));
    } catch {
      // Ignore invalid local state.
    }
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          conversationId,
          messages: messages.slice(-50),
          useAi,
          speakReplies,
          selectedVoiceURI,
          voiceRate,
          voicePitch,
        }),
      );
    } catch {
      // Ignore storage quota/privacy errors.
    }
  }, [conversationId, messages, useAi, speakReplies]);

  useEffect(() => {
    setVoiceSupported(getSpeechRecognition() !== null);
    const supported = typeof window !== "undefined" && "speechSynthesis" in window;
    setTtsSupported(supported);
    if (!supported) return;
    const synth = window.speechSynthesis;
    const loadVoices = () => {
      const voices = synth.getVoices();
      setAvailableVoices(voices);
    };
    loadVoices();
    synth.addEventListener("voiceschanged", loadVoices);
    return () => synth.removeEventListener("voiceschanged", loadVoices);
  }, []);

  useEffect(() => {
    const supabase = getSupabase();
    if (!supabase) return;
    void supabase.auth.getSession().then(({ data }) => setSession(data.session ?? null));
    const { data: sub } = supabase.auth.onAuthStateChange((_event, nextSession) => {
      setSession(nextSession);
    });
    return () => sub.subscription.unsubscribe();
  }, []);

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
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [input]);

  const stopSpeaking = useCallback(() => {
    utteranceQueueRef.current = [];
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setSpeaking(false);
  }, []);

  const authHeaders = useCallback((json = true): HeadersInit => {
    const headers: Record<string, string> = {};
    if (json) headers["Content-Type"] = "application/json";
    const token = session?.access_token;
    if (token) headers.Authorization = `Bearer ${token}`;
    return headers;
  }, [session]);

  const loadConversations = useCallback(async () => {
    if (!session?.access_token) { setConversations([]); return; }
    try {
      const res = await fetch(`${API_URL}/conversations`, { headers: authHeaders(false) });
      if (!res.ok) return;
      const data = (await res.json()) as { conversations?: ConversationSummary[] };
      setConversations(Array.isArray(data.conversations) ? data.conversations : []);
    } catch {
      // ignore
    }
  }, [session?.access_token, authHeaders]);

  const loadKnowledgeDocs = useCallback(async () => {
    if (!session?.access_token) { setDocuments([]); return; }
    try {
      const res = await fetch(`${API_URL}/knowledge/documents`, { headers: authHeaders(false) });
      if (!res.ok) return;
      const data = (await res.json()) as { documents?: KnowledgeDocument[] };
      setDocuments(Array.isArray(data.documents) ? data.documents : []);
    } catch {
      // ignore
    }
  }, [session?.access_token, authHeaders]);

  useEffect(() => {
    void loadKnowledgeDocs();
  }, [loadKnowledgeDocs]);

  const reindexDocument = useCallback(async (doc: KnowledgeDocument) => {
    if (!session?.access_token) return;
    setDocBusyId(doc.id);
    setUploadMsg(null);
    try {
      const res = await fetch(`${API_URL}/knowledge/documents/${encodeURIComponent(doc.id)}/reindex`, {
        method: "POST",
        headers: authHeaders(false),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error((data as { detail?: string }).detail || "Reindex failed");
      setUploadMsg(`Reindexed ${doc.title} (${(data as { chunks?: number }).chunks ?? 0} chunks)`);
      void loadKnowledgeDocs();
    } catch (e) {
      setUploadMsg(e instanceof Error ? e.message : "Reindex failed");
    } finally {
      setDocBusyId(null);
    }
  }, [session?.access_token, authHeaders, loadKnowledgeDocs]);

  const deleteDocument = useCallback(async (doc: KnowledgeDocument) => {
    if (!session?.access_token) return;
    if (!window.confirm(`Delete ${doc.title} and its saved chunks?`)) return;
    setDocBusyId(doc.id);
    setUploadMsg(null);
    try {
      const res = await fetch(`${API_URL}/knowledge/documents/${encodeURIComponent(doc.id)}`, {
        method: "DELETE",
        headers: authHeaders(false),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error((data as { detail?: string }).detail || "Delete failed");
      setUploadMsg(`Deleted ${doc.title}`);
      void loadKnowledgeDocs();
    } catch (e) {
      setUploadMsg(e instanceof Error ? e.message : "Delete failed");
    } finally {
      setDocBusyId(null);
    }
  }, [session?.access_token, authHeaders, loadKnowledgeDocs]);

  const loadConversation = useCallback(async (id: string) => {
    if (!session?.access_token) return;
    try {
      const res = await fetch(`${API_URL}/conversations/${id}/messages`, { headers: authHeaders(false) });
      if (!res.ok) return;
      const data = (await res.json()) as { messages?: any[] };
      const mapped: ChatMessage[] = (data.messages || []).map((m) => ({
        id: m.id || newId(),
        role: m.role,
        content: m.content,
        intent: m.intent ?? undefined,
        confidence: typeof m.confidence === 'number' ? m.confidence : undefined,
        matched: typeof m.matched === 'boolean' ? m.matched : undefined,
        source: m.source ?? undefined,
        matchReason: m.match_reason ?? undefined,
        verifiedNote: m.verified_note ?? undefined,
        ragHits: Array.isArray(m.rag_hits) ? m.rag_hits : undefined,
      }));
      setConversationId(id);
      setMessages(mapped);
      setSidebarOpen(false);
    } catch {
      // ignore
    }
  }, [session?.access_token, authHeaders]);

  const uploadKnowledge = useCallback(async (file: File) => {
    if (!session?.access_token) { setUploadMsg("Sign in to upload knowledge."); return; }
    setUploadBusy(true);
    setUploadMsg(null);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(`${API_URL}/knowledge/upload`, { method: "POST", headers: authHeaders(false), body: form });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error((data as {detail?: string}).detail || "Upload failed");
      setUploadMsg(`Uploaded ${file.name} (${(data as {chunks?: number}).chunks ?? 0} chunks)`);
      void loadConversations();
      void loadKnowledgeDocs();
    } catch (e) {
      setUploadMsg(e instanceof Error ? e.message : "Upload failed");
    } finally {
      setUploadBusy(false);
    }
  }, [session?.access_token, authHeaders, loadKnowledgeDocs]);

  const signOut = useCallback(async () => {
    const supabase = getSupabase();
    if (!supabase) return;
    await supabase.auth.signOut();
    setMessages([]);
    setConversationId(newId());
    setConversations([]);
  }, []);

  useEffect(() => {
    speakRepliesRef.current = speakReplies;
    if (!speakReplies) stopSpeaking();
  }, [speakReplies, stopSpeaking]);

  useEffect(() => {
    void loadConversations();
  }, [loadConversations]);

  useEffect(() => {
    return () => {
      recognitionRef.current?.abort();
      utteranceQueueRef.current = [];
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  const pickVoice = useCallback((): SpeechSynthesisVoice | null => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return null;
    const voices = availableVoices.length > 0 ? availableVoices : window.speechSynthesis.getVoices();
    if (voices.length === 0) return null;
    if (selectedVoiceURI) {
      const selected = voices.find((voice) => voice.voiceURI === selectedVoiceURI);
      if (selected) return selected;
    }
    return (
      voices.find((voice) => /en-US/i.test(voice.lang) && voice.localService) ??
      voices.find((voice) => /en/i.test(voice.lang) && voice.localService) ??
      voices.find((voice) => /en-US/i.test(voice.lang)) ??
      voices.find((voice) => /en/i.test(voice.lang)) ??
      voices[0] ??
      null
    );
  }, [availableVoices, selectedVoiceURI]);

  const speakText = useCallback((text: string) => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    if (typeof SpeechSynthesisUtterance === "undefined") return;
    const chunks = splitForSpeech(text);
    if (chunks.length === 0) return;
    try {
      const synth = window.speechSynthesis;
      synth.cancel();
      utteranceQueueRef.current = [];
      const preferred = pickVoice();

      chunks.forEach((chunk, index) => {
        const utterance = new SpeechSynthesisUtterance(chunk);
        utterance.rate = voiceRate;
        utterance.pitch = voicePitch;
        utterance.lang = preferred?.lang || "en-US";
        if (preferred) utterance.voice = preferred;
        utterance.onstart = () => setSpeaking(true);
        utterance.onend = () => {
          if (index === chunks.length - 1) {
            setSpeaking(false);
            utteranceQueueRef.current = [];
          }
        };
        utterance.onerror = () => {
          setSpeaking(false);
          utteranceQueueRef.current = [];
        };
        utteranceQueueRef.current.push(utterance);
        synth.speak(utterance);
      });
    } catch {
      utteranceQueueRef.current = [];
      setSpeaking(false);
    }
  }, [pickVoice, voicePitch, voiceRate]);

  const sendMessage = useCallback(
    async (text: string, options?: { fromVoice?: boolean }) => {
      const message = text.trim();
      if (!message || loading) return;
      const fromVoice = options?.fromVoice ?? voiceOriginRef.current;
      voiceOriginRef.current = false;

      if (recognitionRef.current) {
        hadVoiceErrorRef.current = true;
        recognitionRef.current.abort();
        recognitionRef.current = null;
        finalTranscriptRef.current = "";
        setListening(false);
      }

      stopSpeaking();

      setMessages((prev) => [...prev, { id: newId(), role: "user", content: message }]);
      setInput("");
      setLoading(true);
      setSidebarOpen(false);

      try {
        let locationPayload: { latitude?: number; longitude?: number; location_name?: string } = {};
        const wantsWeatherHere = /\b(weather|temperature|temp|forecast|rain|humidity|wind)\b/i.test(message)
          && /\b(my area|current location|near me|here|my location|my city|this area|around me)\b/i.test(message);
        if (wantsWeatherHere && typeof navigator !== "undefined" && "geolocation" in navigator) {
          try {
            const pos = await new Promise<GeolocationPosition>((resolve, reject) => {
              navigator.geolocation.getCurrentPosition(resolve, reject, {
                enableHighAccuracy: false,
                timeout: 6000,
                maximumAge: 300000,
              });
            });
            locationPayload = {
              latitude: Number(pos.coords.latitude.toFixed(5)),
              longitude: Number(pos.coords.longitude.toFixed(5)),
              location_name: "Your current location",
            };
          } catch {
            // Fall back to backend IP-based location.
          }
        }

        const response = await fetch(`${API_URL}/chat`, {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            message,
            conversation_id: conversationId,
            use_ai: useAi,
            ...locationPayload,
          }),
        });
        if (!response.ok) {
          if (response.status === 401) throw new Error("AUTH");
          throw new Error(`HTTP ${response.status}`);
        }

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
            ragHits: data.rag_hits,
          },
        ]);
        setStatus("online");
        void loadConversations();
        if (fromVoice && speakRepliesRef.current) speakText(data.response);
      } catch (err) {
        const authErr = err instanceof Error && err.message === "AUTH";
        setMessages((prev) => [
          ...prev,
          {
            id: newId(),
            role: "assistant",
            error: true,
            content: authErr
              ? "Please sign in to continue. Supabase auth is required for this API."
              : "I couldn't reach the Python API. Start it with: python -m uvicorn api:app --reload --port 8000",
          },
        ]);
        setStatus(authErr ? "online" : "offline");
      } finally {
        setLoading(false);
        // Return focus to the composer once the reply lands so the user can keep typing.
        window.setTimeout(() => inputRef.current?.focus(), 0);
      }
    },
    [loading, conversationId, useAi, speakText, stopSpeaking, authHeaders],
  );

  useEffect(() => {
    sendMessageRef.current = (text: string, options?: { fromVoice?: boolean }) => {
      void sendMessage(text, options);
    };
  }, [sendMessage]);

  useEffect(() => {
    if (!selectedVoiceURI || availableVoices.length === 0) return;
    if (!availableVoices.some((v) => v.voiceURI === selectedVoiceURI)) {
      setSelectedVoiceURI("");
    }
  }, [availableVoices, selectedVoiceURI]);

  const voiceOptions = [...availableVoices]
    .filter((v) => /en/i.test(v.lang) || v.default)
    .sort((a, b) => {
      const ad = a.default ? 1 : 0;
      const bd = b.default ? 1 : 0;
      if (ad !== bd) return bd - ad;
      return `${a.lang} ${a.name}`.localeCompare(`${b.lang} ${b.name}`);
    });

  const startListening = useCallback(() => {
    if (loading) return;
    const Constructor = getSpeechRecognition();
    if (!Constructor) {
      setVoiceError("Voice input is not supported in this browser. Try Chrome or Edge.");
      return;
    }

    stopSpeaking();

    if (recognitionRef.current) {
      hadVoiceErrorRef.current = true;
      recognitionRef.current.abort();
      recognitionRef.current = null;
    }

    finalTranscriptRef.current = "";
    hadVoiceErrorRef.current = false;
    setVoiceError(null);

    const recognition = new Constructor();
    recognition.lang = "en-US";
    recognition.continuous = false;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;

    recognition.onstart = () => setListening(true);

    recognition.onresult = (event) => {
      let finalText = "";
      let interimText = "";
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const result = event.results[i];
        const transcript = result[0]?.transcript ?? "";
        if (result.isFinal) finalText += transcript;
        else interimText += transcript;
      }
      if (finalText) {
        finalTranscriptRef.current = `${finalTranscriptRef.current} ${finalText}`.trim();
      }
      const combined = interimText
        ? `${finalTranscriptRef.current} ${interimText}`.trim()
        : finalTranscriptRef.current;
      setInput(combined);
    };

    recognition.onerror = (event) => {
      hadVoiceErrorRef.current = true;
      const messages: Record<string, string> = {
        "not-allowed": "Microphone permission was denied. Allow access and try again.",
        "service-not-allowed": "Microphone access is blocked by the browser.",
        "no-speech": "I didn't catch that. Try speaking again.",
        "audio-capture": "No microphone was found.",
        network: "The speech service could not be reached.",
      };
      setVoiceError(messages[event.error] ?? "Voice input stopped unexpectedly.");
    };

    recognition.onend = () => {
      setListening(false);
      recognitionRef.current = null;
      const text = finalTranscriptRef.current.trim();
      finalTranscriptRef.current = "";
      if (text && !hadVoiceErrorRef.current) {
        sendMessageRef.current(text, { fromVoice: true });
      } else {
        setInput("");
      }
    };

    recognitionRef.current = recognition;
    try {
      recognition.start();
      setListening(true);
    } catch {
      setVoiceError("Could not start the microphone. Check browser permissions.");
      setListening(false);
    }
  }, [loading]);

  const stopListening = useCallback(() => {
    recognitionRef.current?.stop();
  }, []);

  const toggleListening = useCallback(() => {
    if (listening) stopListening();
    else startListening();
  }, [listening, startListening, stopListening]);

  const toggleSpeakReplies = useCallback(() => {
    setSpeakReplies((value) => !value);
  }, []);

  const clearChat = useCallback(async () => {
    hadVoiceErrorRef.current = true;
    recognitionRef.current?.abort();
    recognitionRef.current = null;
    finalTranscriptRef.current = "";
    setListening(false);
    setVoiceError(null);
    stopSpeaking();
    try {
      await fetch(`${API_URL}/conversations/${conversationId}`, { method: "DELETE", headers: authHeaders(false) });
    } catch {
      // Clearing local messages still works if the API is offline.
    }
    setMessages([]);
    setConversationId(newId());
    setSidebarOpen(false);
  }, [conversationId, authHeaders, stopSpeaking]);

  const copyMessage = useCallback(async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => {
        setCopiedId((current) => (current === id ? null : current));
      }, 1600);
    } catch {
      // Clipboard can be blocked; leave the UI unchanged.
    }
  }, []);

  const topicName = apiInfo?.topic_name ?? apiInfo?.llm.topic_name ?? "AI Assistant";
  const prompts = DEFAULT_PROMPTS;
  const patternCount = apiInfo?.pattern_count ?? 0;
  const intentCount = apiInfo?.intents.length ?? 0;
  const provider = apiInfo?.llm.enabled ? apiInfo.llm.provider : null;
  const providerLine = provider
    ? `${provider}${apiInfo?.llm.model ? ` · ${apiInfo.llm.model}` : ""}`
    : "Local knowledge base";
  const statusLabel =
    status === "checking" ? "Connecting" : status === "online" ? "Online" : "Offline";
  const threadTitle = messages.find((m) => m.role === "user")?.content ?? "New conversation";

  return (
    <main className="app">
      {sidebarOpen && (
        <button
          type="button"
          className="sidebar-backdrop"
          onClick={() => setSidebarOpen(false)}
          aria-label="Close sidebar"
        />
      )}

      <aside className={`sidebar${sidebarOpen ? " open" : ""}`} aria-label="Sidebar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <Waves size={18} />
          </div>
          <div className="brand-copy">
            <span className="brand-name">{topicName || "AI Assistant"}</span>
            <span className="brand-sub">AI assistant</span>
          </div>
          <button
            type="button"
            className="icon-btn sidebar-close"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close sidebar"
          >
            <X size={16} />
          </button>
        </div>

        <button type="button" className="new-chat" onClick={() => void clearChat()}>
          <Plus size={16} />
          <span>New chat</span>
        </button>

        <div className="side-scroll">
          <div className="side-group">
            <p className="side-label">Account</p>
            {hasSupabaseConfig() ? (
              session ? (
                <div className="auth-box">
                  <div className="stat-row"><span>Signed in</span><b title={session.user.email ?? ""}>{session.user.email ?? "User"}</b></div>
                  <button type="button" className="auth-btn" onClick={() => void signOut()}>Sign out</button>
                </div>
              ) : (
                <div className="auth-box">
                  <Link href="/login" className="auth-btn auth-link">Sign in</Link>
                  <Link href="/signup" className="auth-btn ghost auth-link">Create account</Link>
                </div>
              )
            ) : (
              <p className="side-empty">Supabase env not configured</p>
            )}
          </div>

          <div className="side-group">
            <p className="side-label">Conversations</p>
            {conversations.length > 0 ? (
              <div className="thread-list">
                {conversations.map((c) => (
                  <button key={c.id} type="button" className={`thread-item${c.id === conversationId ? " active" : ""}`} title={c.title} onClick={() => void loadConversation(c.id)}>
                    <MessageSquare size={14} />
                    <span>{c.title}</span>
                  </button>
                ))}
              </div>
            ) : messages.length > 0 ? (
              <div className="thread-item active" title={threadTitle}>
                <MessageSquare size={14} />
                <span>{threadTitle}</span>
              </div>
            ) : (
              <p className="side-empty">No conversations yet</p>
            )}
          </div>

          <div className="side-group">
            <p className="side-label">Knowledge</p>
            {session ? (
              <label className="upload-row">
                <input type="file" accept=".md,.txt,.csv,.pdf,text/plain,text/markdown,text/csv,application/pdf" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) void uploadKnowledge(f); e.currentTarget.value = ""; }} />
                <span className="auth-btn auth-link">{uploadBusy ? "Uploading..." : "Upload .md/.txt/.csv/.pdf"}</span>
              </label>
            ) : (
              <p className="side-empty">Sign in to upload docs (.md/.txt/.csv/.pdf)</p>
            )}
            {session && documents.length > 0 && (
              <div className="doc-list">
                {documents.map((doc) => (
                  <div className="doc-item" key={doc.id}>
                    <div className="doc-copy">
                      <span title={doc.title}>{doc.title}</span>
                      <small>{doc.chunk_count} chunks</small>
                    </div>
                    <button
                      type="button"
                      className="icon-btn"
                      disabled={docBusyId === doc.id}
                      onClick={() => void reindexDocument(doc)}
                      aria-label={`Reindex ${doc.title}`}
                      title="Reindex with current chunking"
                    >
                      <RefreshCw size={13} />
                    </button>
                    <button
                      type="button"
                      className="icon-btn"
                      disabled={docBusyId === doc.id}
                      onClick={() => void deleteDocument(doc)}
                      aria-label={`Delete ${doc.title}`}
                      title="Delete document and chunks"
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                ))}
              </div>
            )}
            {uploadMsg && <p className="side-empty">{uploadMsg}</p>}
            <div className="stat-row">
              <Database size={14} />
              <span>Patterns</span>
              <b>{patternCount || "?"}</b>
            </div>
            <div className="stat-row">
              <Zap size={14} />
              <span>Intents</span>
              <b>{intentCount || "?"}</b>
            </div>
            <div className="stat-row">
              <Globe size={14} />
              <span>Mode</span>
              <b>{provider ?? "Local"}</b>
            </div>
          </div>

          <div className="side-group">
            <p className="side-label">About</p>
            <p className="side-about">
              Grounded answers from a local intent matcher, with verified notes and optional AI
              phrasing.
            </p>
          </div>
        </div>

        <div className="side-footer">
          <button
            type="button"
            role="switch"
            aria-checked={useAi}
            className="switch-row"
            onClick={() => setUseAi((value) => !value)}
          >
            <span className="switch-label">
              <Sparkles size={14} />
              <span>
                AI phrasing
                <small>{useAi ? "Friendly AI rewrite" : "Verified notes only"}</small>
              </span>
            </span>
            <span className={`switch${useAi ? " on" : ""}`} aria-hidden="true">
              <span className="knob" />
            </span>
          </button>
          {ttsSupported && (
            <>
              <button
                type="button"
                role="switch"
                aria-checked={speakReplies}
                className="switch-row"
                onClick={toggleSpeakReplies}
              >
                <span className="switch-label">
                  <Volume2 size={14} />
                  <span>
                    Spoken replies
                    <small>{speakReplies ? "Voice answers read aloud" : "Voice replies muted"}</small>
                  </span>
                </span>
                <span className={`switch${speakReplies ? " on" : ""}`} aria-hidden="true">
                  <span className="knob" />
                </span>
              </button>

              <div className="voice-settings">
                <label className="voice-setting">
                  <span>Voice</span>
                  <select
                    className="voice-select"
                    value={selectedVoiceURI}
                    onChange={(e) => {
                      setSelectedVoiceURI(e.target.value);
                      stopSpeaking();
                    }}
                  >
                    <option value="">Auto (best available)</option>
                    {voiceOptions.map((voice) => (
                      <option key={voice.voiceURI} value={voice.voiceURI}>
                        {voice.name} ({voice.lang}){voice.default ? " - default" : ""}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="voice-setting">
                  <span>Speed {voiceRate.toFixed(2)}x</span>
                  <input
                    className="voice-range"
                    type="range"
                    min="0.75"
                    max="1.3"
                    step="0.05"
                    value={voiceRate}
                    onChange={(e) => setVoiceRate(Number(e.target.value))}
                  />
                </label>

                <label className="voice-setting">
                  <span>Pitch {voicePitch.toFixed(2)}</span>
                  <input
                    className="voice-range"
                    type="range"
                    min="0.8"
                    max="1.2"
                    step="0.05"
                    value={voicePitch}
                    onChange={(e) => setVoicePitch(Number(e.target.value))}
                  />
                </label>

                <button
                  type="button"
                  className="voice-test-btn"
                  onClick={() => speakText("Hello. This is the selected assistant voice.")}
                  disabled={speaking}
                >
                  Test voice
                </button>
              </div>
            </>
          )}
          <p className="side-note" title={providerLine}>
            {providerLine}
          </p>
        </div>
      </aside>

      <section className="workspace">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="icon-btn menu-btn"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open sidebar"
            >
              <Menu size={18} />
            </button>
            <div className="model-pill">
              <span>{topicName ?? "Assistant"}</span>
              <ChevronDown size={14} className="model-chev" />
            </div>
            <span className="model-tag">{apiInfo?.llm.enabled ? "AI + local" : "Local"}</span>
          </div>
          <div className="topbar-right">
            <span className={`status ${status}`} role="status">
              <span className="status-dot" aria-hidden="true" />
              {statusLabel}
            </span>
            {ttsSupported && (
              <button
                type="button"
                className={`icon-btn${speakReplies ? " active" : ""}${speaking ? " speaking" : ""}`}
                onClick={toggleSpeakReplies}
                aria-pressed={speakReplies}
                aria-label={speakReplies ? "Turn off spoken replies" : "Read replies aloud"}
                title={
                  speakReplies
                    ? speaking
                      ? "Reading the answer aloud — click to mute"
                      : "Spoken replies on"
                    : "Read replies aloud (voice chats auto-reply)"
                }
              >
                {speakReplies ? <Volume2 size={16} /> : <VolumeX size={16} />}
              </button>
            )}
            <button
              type="button"
              className="icon-btn"
              onClick={() => void clearChat()}
              disabled={messages.length === 0}
              aria-label="Clear conversation"
              title="Clear conversation"
            >
              <Trash2 size={16} />
            </button>
          </div>
        </header>

        <div className="thread" aria-live="polite" aria-atomic="false">
          <div className="thread-inner">
            {messages.length === 0 && !loading ? (
              <div className="empty">
                <div className="holo-wrap" aria-hidden="true">
                  <HoloMosaic
                    className="holo-canvas"
                    color="#050507"
                    metalColor="#eef0ff"
                    spectrum="cool"
                    tileSize={1.05}
                    gap={0.1}
                    roundness={0.24}
                    bevel={0.4}
                    scatter={0.34}
                    tilt={0.4}
                    swirl={1.1}
                    ripple={0.7}
                    bands={1.5}
                    softness={0.55}
                    intensity={1.15}
                    saturation={0.2}
                    glitter={0.7}
                    sheen={0.9}
                    grain={0.06}
                    speed={0.35}
                    intro
                    mouseInteraction
                    flipOnClick
                    mouseStrength={0.9}
                    mouseRadius={0.28}
                    fade={0.14}
                    opacity={0.92}
                  />
                  <div className="holo-overlay" />
                  <div className="holo-caption">
                    <span className="holo-tag">
                      <span className="holo-pulse" />
                      Knowledge assistant
                    </span>
                    <span className="holo-stat">
                      {patternCount || "—"} patterns · {intentCount || "—"} intents
                    </span>
                  </div>
                </div>

                <div className="hello">
                  <div className="hero-orb" aria-hidden="true">
                    <CrystalizedBall
                      preset="aurora"
                      theme="dark"
                      size={1}
                      speed={0.8}
                      interactive={false}
                      intro
                      particleCount={9000}
                      glow={1.15}
                      haze={0.6}
                      className="hero-orb-ball"
                    />
                  </div>
                  <h1>What can I help with?</h1>
                  <p>
                    Ask anything in your own words.
                    Answers use your local knowledge, uploaded documents, and configured AI when available.
                  </p>
                </div>

                <div className="prompt-grid">
                  {prompts.map((item, index) => {
                    const Icon = PROMPT_ICONS[index % PROMPT_ICONS.length];
                    return (
                      <button
                        key={item.prompt}
                        type="button"
                        className="prompt-card"
                        onClick={() => void sendMessage(item.prompt)}
                        disabled={loading}
                      >
                        <span className="prompt-icon" aria-hidden="true">
                          <Icon size={16} />
                        </span>
                        <span className="prompt-copy">
                          <span className="prompt-title">{item.title}</span>
                          <span className="prompt-desc">{item.desc}</span>
                        </span>
                        <ArrowUp size={14} className="prompt-arrow" aria-hidden="true" />
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : (
              messages.map((message) =>
                message.role === "user" ? (
                  <div key={message.id} className="msg user">
                    <div className="user-col">
                      <div className="user-bubble">
                        <RichText text={message.content} />
                      </div>
                      <div className="msg-actions user-actions">
                        <button
                          type="button"
                          className="icon-btn"
                          onClick={() => void copyMessage(message.id, message.content)}
                          aria-label="Copy message"
                          title="Copy message"
                        >
                          {copiedId === message.id ? <Check size={14} /> : <Copy size={14} />}
                        </button>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div key={message.id} className="msg assistant">
                    <div className="assistant-avatar" aria-hidden="true">
                      <Waves size={14} />
                    </div>
                    <div className="assistant-body">
                      <div className={`assistant-text${message.error ? " error" : ""}`}>
                        <RichText text={message.content} />
                      </div>

                      {message.verifiedNote && (
                        <div className="verified-note">
                          <ShieldCheck size={13} />
                          <span>{message.verifiedNote}</span>
                        </div>
                      )}

                      {message.ragHits && message.ragHits.length > 0 && (
                        <details className="rag-sources">
                          <summary>
                            <ShieldCheck size={13} />
                            <span>
                              Sources ({message.ragHits.length})
                              <small>from your knowledge base</small>
                            </span>
                          </summary>
                          <div className="rag-source-list">
                            {message.ragHits.slice(0, 4).map((hit, index) => (
                              <div className="rag-source" key={`${message.id}-source-${index}`}>
                                <span className="rag-source-title">
                                  {index + 1}. {hit.tag ?? hit.source}
                                </span>
                                <span className="rag-source-meta">
                                  {hit.kind} · score {Math.round(hit.score * 100)}%
                                </span>
                                {hit.chunk_id && (
                                  <span className="rag-source-meta" title={hit.chunk_id}>
                                    {hit.chunk_id}
                                  </span>
                                )}
                              </div>
                            ))}
                          </div>
                        </details>
                      )}

                      {message.intent && (
                        <div className="meta">
                          {message.source && (
                            <span className={`badge ${message.source}`}>
                              {message.intent === "code_explain"
                                ? message.source === "llm"
                                  ? "AI explained"
                                  : "Local explainer"
                                : message.source === "llm"
                                  ? "AI answer"
                                  : message.source === "rag"
                                    ? "Knowledge note"
                                    : "Knowledge base"}
                            </span>
                          )}
                          <span className="badge">intent · {message.intent}</span>
                          {typeof message.confidence === "number" && (
                            <span className="badge">
                              {Math.round(message.confidence * 100)}% match
                            </span>
                          )}
                          {message.matchReason && message.matchReason !== "matched" && (
                            <span className="badge warn">{message.matchReason}</span>
                          )}
                        </div>
                      )}

                      <div className="msg-actions">
                        <button
                          type="button"
                          className="icon-btn"
                          onClick={() => void copyMessage(message.id, message.content)}
                          aria-label="Copy answer"
                          title="Copy answer"
                        >
                          {copiedId === message.id ? <Check size={14} /> : <Copy size={14} />}
                        </button>
                      </div>

                      {message.suggestions && message.suggestions.length > 0 && (
                        <div className="inline-prompts">
                          {message.suggestions.map((suggestion) => (
                            <button
                              key={`${message.id}-${suggestion}`}
                              type="button"
                              className="inline-prompt"
                              onClick={() => void sendMessage(suggestion)}
                              disabled={loading}
                            >
                              <span>{suggestion}</span>
                              <ArrowUp size={12} aria-hidden="true" />
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                ),
              )
            )}

            {loading && (
              <div className="msg assistant">
                <div className="assistant-avatar" aria-hidden="true">
                  <Waves size={14} />
                </div>
                <div className="assistant-body typing-row">
                  <span className="typing" aria-label="Assistant is typing">
                    <i />
                    <i />
                    <i />
                  </span>
                  <span className="typing-text">Searching the knowledge base…</span>
                </div>
              </div>
            )}

            <div ref={bottomRef} />
          </div>
        </div>

        <div className="composer-dock">
          <div className="composer-inner">
            {(listening || voiceError) && (
              <div
                className={`voice-status${voiceError ? " error" : ""}`}
                role="status"
                aria-live="polite"
              >
                {voiceError ? (
                  <>
                    <span>{voiceError}</span>
                    <button
                      type="button"
                      className="voice-dismiss"
                      onClick={() => setVoiceError(null)}
                      aria-label="Dismiss voice message"
                    >
                      <X size={13} />
                    </button>
                  </>
                ) : (
                  <div className="voice-listening">
                    <span className="voice-ball" aria-hidden="true">
                      <CrystalizedBall
                        preset="aurora"
                        theme="dark"
                        size={0.92}
                        speed={1.15}
                        interactive={false}
                        intro
                        particleCount={7000}
                        glow={1.2}
                        haze={0.65}
                        className="voice-ball-canvas"
                      />
                    </span>
                    <div className="voice-listening-copy">
                      <span className="voice-listening-title">Listening</span>
                      <span className="voice-listening-sub">Speak naturally — I&apos;m here.</span>
                    </div>
                    <button type="button" className="voice-stop" onClick={stopListening}>
                      Stop
                    </button>
                  </div>
                )}
              </div>
            )}
            <form
              className={`composer-box${listening ? " listening" : ""}`}
              onSubmit={(event) => {
                event.preventDefault();
                void sendMessage(input);
              }}
            >
              <button
                type="button"
                className={`composer-tool${useAi ? " on" : ""}`}
                onClick={() => setUseAi((value) => !value)}
                aria-pressed={useAi}
                aria-label={useAi ? "Turn off AI phrasing" : "Turn on AI phrasing"}
                title={useAi ? "AI phrasing on" : "AI phrasing off"}
              >
                <Sparkles size={17} />
              </button>

              <label htmlFor="chat-input" className="sr-only">
                Your message
              </label>
              <textarea
                id="chat-input"
                ref={inputRef}
                rows={1}
                value={input}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    void sendMessage(input);
                  }
                }}
                placeholder={
                  listening
                    ? "Listening…"
                    : topicName
                      ? `Ask about ${topicName.toLowerCase()}…`
                      : "Ask me anything…"
                }
                autoComplete="off"
                disabled={loading}
              />

              {voiceSupported && (
                <button
                  type="button"
                  className={`composer-tool mic-btn${listening ? " listening" : ""}`}
                  onClick={toggleListening}
                  disabled={loading}
                  aria-pressed={listening}
                  aria-label={listening ? "Stop voice input" : "Ask by voice"}
                  title={listening ? "Stop listening" : "Ask by voice"}
                >
                  <Mic size={17} />
                  {listening && <span className="mic-ring" aria-hidden="true" />}
                </button>
              )}

              <button
                className="send-btn"
                type="submit"
                disabled={loading || !input.trim()}
                aria-label="Send message"
              >
                {loading ? <span className="spinner" aria-hidden="true" /> : <ArrowUp size={18} />}
              </button>
            </form>

            <p className="composer-note">
              <span>{providerLine}</span>
              <span className="dot-sep" aria-hidden="true">
                ·
              </span>
              <span>Verified notes are shown with each answer</span>
            </p>
          </div>
        </div>
      </section>
    </main>
  );
}
