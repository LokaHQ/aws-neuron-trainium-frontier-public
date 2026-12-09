import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { useState } from "react";
import { apiBase, fileUrl } from "./types";

function ReportFigure({
  src,
  alt,
  title,
}: {
  src?: string;
  alt?: string;
  title?: string;
}) {
  const [failed, setFailed] = useState(false);
  const caption = title ?? alt ?? "Research figure";
  if (!src?.startsWith(apiBase + "files/") || failed)
    return (
      <span className="figure-missing">
        {caption} — {failed ? "image unavailable" : "use a local run artifact"}
      </span>
    );
  return (
    <span className="report-figure">
      <a
        href={src}
        target="_blank"
        rel="noreferrer"
        title="Open figure at full size"
      >
        <img
          src={src}
          alt={alt ?? caption}
          loading="lazy"
          decoding="async"
          onError={() => setFailed(true)}
        />
      </a>
      <span className="figure-caption">{caption} · Click to enlarge</span>
    </span>
  );
}
export function MarkdownView({
  markdown,
  report,
  publishedFiles,
}: {
  markdown: string;
  report: string;
  publishedFiles?: ReadonlySet<string>;
}) {
  const resolve = (href?: string): string | undefined => {
    if (!href) return undefined;
    if (href.startsWith("#")) return href;
    if (/^https?:\/\//.test(href)) return href;
    const resolved = new URL(href, "http://research.local/" + report);
    const path = decodeURIComponent(resolved.pathname.slice(1));
    if (["AGENTS.md", "README.md", "report-template.md"].includes(path))
      return apiBase + "documents/" + path + resolved.hash;
    return path.startsWith("runs/") && (!publishedFiles || publishedFiles.has(path))
      ? fileUrl(path) + resolved.hash
      : undefined;
  };
  return (
    <article className="markdown">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => (
            <a href={resolve(href)} target="_blank" rel="noreferrer">
              {children}
            </a>
          ),
          img: ({ src, alt, title }) => (
            <ReportFigure
              key={src}
              src={resolve(src)}
              alt={alt}
              title={title}
            />
          ),
        }}
      >
        {markdown}
      </ReactMarkdown>
    </article>
  );
}
