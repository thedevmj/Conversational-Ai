export type Role = "user" | "assistant";
export type ReplySource = "llm" | "local";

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

export interface HealthResponse {
  status: string;
  pattern_count: number;
  intents: string[];
  topic_name?: string;
  llm: LlmInfo;
}
