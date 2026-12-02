"use client";

import { Check, Copy } from "lucide-react";
import { memo, useRef, useState } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import remarkGfm from "remark-gfm";
import { Button } from "@/components/ui/button";

function CodeBlock({ children }: { children?: React.ReactNode }) {
  const ref = useRef<HTMLPreElement>(null);
  const [copied, setCopied] = useState(false);

  // The language is on the nested <code class="language-xyz">.
  const child = Array.isArray(children) ? children[0] : children;
  const className = (child as React.ReactElement<{ className?: string }> | undefined)?.props?.className ?? "";
  const language = /language-([\w-]+)/.exec(className)?.[1];

  async function copy() {
    try {
      await navigator.clipboard.writeText(ref.current?.textContent ?? "");
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // clipboard blocked (insecure context); nothing useful to do
    }
  }

  return (
    <div className="group/code relative">
      <div className="absolute top-2 right-2 z-10 flex items-center gap-2">
        {language ? <span className="text-xs text-muted-foreground">{language}</span> : null}
        <Button variant="outline" size="xs" onClick={copy} aria-label="Copy code">
          {copied ? <Check /> : <Copy />} {copied ? "Copied" : "Copy"}
        </Button>
      </div>
      <pre ref={ref} className="pt-10">
        {children}
      </pre>
    </div>
  );
}

const components: Components = {
  pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
  table: ({ children }) => (
    <div className="table-wrap">
      <table>{children}</table>
    </div>
  ),
  a: ({ href, children }) => (
    <a href={href} target="_blank" rel="noopener noreferrer">
      {children}
    </a>
  ),
};

/** Renders an answer: GFM tables and lists, links, and highlighted code. */
export const Markdown = memo(function Markdown({ content }: { content: string }) {
  return (
    <div className="markdown">
      <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[[rehypeHighlight, { detect: true, ignoreMissing: true }]]} components={components}>
        {content}
      </ReactMarkdown>
    </div>
  );
});
