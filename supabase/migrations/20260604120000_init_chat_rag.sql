-- Supabase schema for chat history, auth-scoped data, and pgvector RAG.
create extension if not exists pgcrypto;
create extension if not exists vector;

-- Profiles (optional, tied to auth.users)
create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  email text,
  display_name text,
  created_at timestamptz not null default now()
);

alter table public.profiles enable row level security;
create policy "profiles_select_own" on public.profiles for select using (auth.uid() = id);
create policy "profiles_insert_own" on public.profiles for insert with check (auth.uid() = id);
create policy "profiles_update_own" on public.profiles for update using (auth.uid() = id);

-- Conversations
create table if not exists public.conversations (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  title text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index if not exists conversations_user_updated_idx on public.conversations(user_id, updated_at desc);

alter table public.conversations enable row level security;
create policy "conversations_select_own" on public.conversations for select using (auth.uid() = user_id);
create policy "conversations_insert_own" on public.conversations for insert with check (auth.uid() = user_id);
create policy "conversations_update_own" on public.conversations for update using (auth.uid() = user_id);
create policy "conversations_delete_own" on public.conversations for delete using (auth.uid() = user_id);

-- Messages
create table if not exists public.messages (
  id uuid primary key default gen_random_uuid(),
  conversation_id uuid not null references public.conversations(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  role text not null check (role in ('user','assistant','system')),
  content text not null,
  intent text,
  confidence double precision,
  matched boolean,
  source text,
  match_reason text,
  verified_note text,
  rag_hits jsonb not null default '[]'::jsonb,
  created_at timestamptz not null default now()
);
create index if not exists messages_conversation_created_idx on public.messages(conversation_id, created_at asc);

alter table public.messages enable row level security;
create policy "messages_select_own" on public.messages for select using (auth.uid() = user_id);
create policy "messages_insert_own" on public.messages for insert with check (auth.uid() = user_id);
create policy "messages_delete_own" on public.messages for delete using (auth.uid() = user_id);

-- Knowledge documents metadata (files live in Storage bucket 'knowledge')
create table if not exists public.knowledge_documents (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  storage_path text not null,
  title text,
  mime_type text,
  size_bytes bigint,
  created_at timestamptz not null default now(),
  unique(user_id, storage_path)
);

alter table public.knowledge_documents enable row level security;
create policy "knowledge_documents_select_own" on public.knowledge_documents for select using (auth.uid() = user_id);
create policy "knowledge_documents_insert_own" on public.knowledge_documents for insert with check (auth.uid() = user_id);
create policy "knowledge_documents_delete_own" on public.knowledge_documents for delete using (auth.uid() = user_id);

-- RAG chunks with pgvector embeddings. 384 dims matches all-MiniLM-L6-v2.
create table if not exists public.rag_chunks (
  id bigserial primary key,
  user_id uuid references auth.users(id) on delete cascade, -- null = global/shared intent chunks
  doc_id uuid references public.knowledge_documents(id) on delete cascade,
  chunk_id text not null,
  source text not null,
  kind text not null check (kind in ('intent','doc')),
  tag text,
  content text not null,
  embedding vector(384) not null,
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);
create unique index if not exists rag_chunks_chunk_user_uidx
  on public.rag_chunks (chunk_id, coalesce(user_id, '00000000-0000-0000-0000-000000000000'::uuid));
create index if not exists rag_chunks_user_idx on public.rag_chunks(user_id);
create index if not exists rag_chunks_kind_idx on public.rag_chunks(kind);
create index if not exists rag_chunks_embedding_idx on public.rag_chunks using ivfflat (embedding vector_cosine_ops) with (lists = 100);

alter table public.rag_chunks enable row level security;
create policy "rag_chunks_select_global_or_own" on public.rag_chunks
  for select using (user_id is null or auth.uid() = user_id);
create policy "rag_chunks_insert_own_or_service" on public.rag_chunks
  for insert with check (user_id is null or auth.uid() = user_id);
create policy "rag_chunks_delete_own" on public.rag_chunks
  for delete using (auth.uid() = user_id);

-- Similarity search RPC. Returns global intent chunks + user doc chunks.
create or replace function public.match_rag_chunks(
  query_embedding vector(384),
  match_count int default 5,
  match_threshold float default 0.25,
  p_user_id uuid default null
)
returns table (
  chunk_id text,
  source text,
  kind text,
  tag text,
  content text,
  score float
)
language sql stable
as $$
  select
    c.chunk_id,
    c.source,
    c.kind,
    c.tag,
    c.content,
    1 - (c.embedding <=> query_embedding) as score
  from public.rag_chunks c
  where (c.user_id is null or c.user_id = p_user_id)
    and 1 - (c.embedding <=> query_embedding) >= match_threshold
  order by c.embedding <=> query_embedding
  limit match_count;
$$;