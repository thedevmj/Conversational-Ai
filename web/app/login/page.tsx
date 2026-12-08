"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import type { Session } from "@supabase/supabase-js";
import { getSupabase, hasSupabaseConfig } from "@/lib/supabase";
import { Waves } from "lucide-react";

export default function LoginPage() {
  const router = useRouter();
  const [session, setSession] = useState<Session | null>(null);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const supabase = getSupabase();
    if (!supabase) return;
    void supabase.auth.getSession().then(({ data }) => {
      setSession(data.session ?? null);
      if (data.session) router.replace("/");
    });
    const { data: sub } = supabase.auth.onAuthStateChange((_e, s) => {
      setSession(s);
      if (s) router.replace("/");
    });
    return () => sub.subscription.unsubscribe();
  }, [router]);

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    const supabase = getSupabase();
    if (!supabase) return setError("Supabase is not configured.");
    setBusy(true);
    setError(null);
    const { error } = await supabase.auth.signInWithPassword({ email: email.trim(), password });
    if (error) setError(error.message);
    setBusy(false);
  }

  return (
    <main className="auth-page">
      <div className="auth-card">
        <div className="auth-brand"><span className="brand-mark"><Waves size={18} /></span><span>AI Assistant</span></div>
        <h1>Sign in</h1>
        <p className="auth-sub">Continue to your conversations.</p>
        {!hasSupabaseConfig() ? (
          <p className="auth-error">Supabase env is not configured.</p>
        ) : session ? (
          <p className="auth-sub">Redirecting...</p>
        ) : (
          <form onSubmit={onSubmit} className="auth-form">
            <label>Email<input className="auth-input" type="email" value={email} onChange={(e) => setEmail(e.target.value)} required /></label>
            <label>Password<input className="auth-input" type="password" value={password} onChange={(e) => setPassword(e.target.value)} required /></label>
            {error && <p className="auth-error">{error}</p>}
            <button className="auth-btn primary" type="submit" disabled={busy || !email || !password}>{busy ? "Signing in..." : "Sign in"}</button>
          </form>
        )}
        <p className="auth-alt">No account? <Link href="/signup">Sign up</Link></p>
        <p className="auth-alt"><Link href="/">Back to chat</Link></p>
      </div>
    </main>
  );
}
