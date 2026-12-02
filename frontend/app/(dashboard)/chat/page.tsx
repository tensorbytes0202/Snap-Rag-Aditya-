import type { Metadata } from "next";
import { ChatView } from "@/components/chat/chat-view";

export const metadata: Metadata = { title: "New chat" };

export default async function NewChatPage({ searchParams }: { searchParams: Promise<{ n?: string; doc?: string }> }) {
  // `?n=<timestamp>` is how "New chat" forces a fresh, empty ChatView;
  // `?doc=<filename>` starts it on that document (from the Library).
  const { n, doc } = await searchParams;
  return <ChatView key={`${n ?? "new"}:${doc ?? ""}`} initialDocument={doc} />;
}
