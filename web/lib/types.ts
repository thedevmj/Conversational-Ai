export type Role = "user" | "assistant";
export type ReplySource = "llm" | "local" | "rag";

export interface ChatMessage {
  id: string;
  role: Role;
  content: string;
  intent?: string;
  confidence?: number;
  matched?: boolean;
  source?: ReplySource;
  error?: boolean;
  matchReason?: string;
  suggestions?: string[];
  verifiedNote?: string | null;
  ragHits?: RagHit[];
}

export interface RagHit {
  chunk_id?: string;
  source: string;
  kind: string;
  score: number;
  text: string;
  tag: string | null;
}

export interface ChatResponse {
  response: string;
  intent: string;
  confidence: number;
  matched: boolean;
  normalized: string;
  matches: [string, number][];
  source: ReplySource;
  llm_provider: string | null;
  conversation_id: string;
  match_reason: string;
  suggestions: string[];
  verified_note: string | null;
  rag_hits?: RagHit[];
}

export interface LlmInfo {
  enabled: boolean;
  provider: string;
  model: string;
  reason: string | null;
  general_fallback: boolean;
  last_error?: string | null;
  topic_name?: string | null;
  topic_focus?: string | null;
}

export interface RagInfo {
  enabled: boolean;
  ready: boolean;
  model: string;
  knowledge_dir: string;
  chunks: number;
  top_k: number;
  min_score: number;
  last_error?: string | null;
}

export interface IntentModelInfo {
  enabled: boolean;
  backend: string;
  path?: string | null;
  threshold?: number | null;
  labels?: number;
}

export interface HealthResponse {
  status: string;
  pattern_count: number;
  intents: string[];
  topic_name?: string;
  intent_model?: IntentModelInfo;
  llm: LlmInfo;
  rag?: RagInfo;
}

export interface ConversationSummary {
  id: string;
  title: string;
  updated_at?: string | null;
}

export interface KnowledgeDocument {
  id: string;
  title: string;
  storage_path: string;
  mime_type: string | null;
  size_bytes: number;
  created_at: string | null;
  chunk_count: number;
}
