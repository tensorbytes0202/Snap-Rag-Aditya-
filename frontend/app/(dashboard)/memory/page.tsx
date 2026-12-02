import type { Metadata } from "next";
import { MemoryView } from "@/components/memory/memory-view";

export const metadata: Metadata = { title: "Memory" };

export default async function MemoryPage({ searchParams }: { searchParams: Promise<{ c?: string }> }) {
  const { c } = await searchParams;
  return <MemoryView key={c ?? "none"} initialId={c} />;
}
