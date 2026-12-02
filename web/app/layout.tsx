import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Simple AI Chatbot",
  description: "A rule-based chatbot built with NLTK, TF-IDF, FastAPI and Next.js.",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
