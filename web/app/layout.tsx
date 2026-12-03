import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Marine Life Chatbot",
  description: "A modern hybrid AI chatbot with local intent matching, verified knowledge, and optional LLM replies.",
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
