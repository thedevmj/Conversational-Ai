-- Storage bucket for uploaded knowledge documents.
-- The API also creates this bucket on demand (service role), but keeping it in
-- a migration makes fresh environments consistent.

insert into storage.buckets (id, name, public)
values ('knowledge', 'knowledge', false)
on conflict (id) do nothing;
