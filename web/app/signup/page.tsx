"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { getSupabase, hasSupabaseConfig } from "@/lib/supabase";
import { Waves } from "lucide-react";

export default function SignupPage() {
  const router = useRouter();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  useEffect(() => {
    const supabase = getSupabase();
    if (!supabase) return;
    void supabase.auth.getSession().then(({ data }) => {
      if (data.session) router.replace("/");
    });
  }, [router]);

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    const supabase = getSupabase();
    if (!supabase) return setError("Supabase is not configured.");
    setBusy(true);
    setError(null);
    setMessage(null);
    const { data, error } = await supabase.auth.signUp({ email: email.trim(), password });
    if (error) setError(error.message);
    else if (data.session) router.replace("/");
    else setMessage("Check your email to confirm your account, then sign in.");
    setBusy(false);
  }

  return (
    <main className="auth-page">
      <div className="auth-card">
        <div className="auth-brand"><span className="brand-mark"><Waves size={18} /></span><span>AI Assistant</span></div>
        <h1>Create account</h1>
        <p className="auth-sub">Save your conversations across devices.</p>
        {!hasSupabaseConfig() ? (
          <p className="auth-error">Supabase env is not configured.</p>
        ) : (
          <form onSubmit={onSubmit} className="auth-form">
            <label>Email<input className="auth-input" type="email" value={email} onChange={(e) => setEmail(e.target.value)} required /></label>
            <label>Password<input className="auth-input" type="password" value={password} onChange={(e) => setPassword(e.target.value)} minLength={6} required /></label>
            {error && <p className="auth-error">{error}</p>}
            {message && <p className="auth-ok">{message}</p>}
            <button className="auth-btn primary" type="submit" disabled={busy || !email || !password}>{busy ? "Creating..." : "Create account"}</button>
          </form>
        )}
        <p className="auth-alt">Already have an account? <Link href="/login">Sign in</Link></p>
        <p className="auth-alt"><Link href="/">Back to chat</Link></p>
      </div>
    </main>
  );
}
