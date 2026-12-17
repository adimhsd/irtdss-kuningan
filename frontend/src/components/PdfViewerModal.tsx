import { X, ExternalLink, FileText } from "lucide-react";

interface Props {
  filename: string | null;
  title?: string;
  articleSection?: string;
  onClose: () => void;
}

export function PdfViewerModal({ filename, title, articleSection, onClose }: Props) {
  if (!filename) return null;
  const pdfUrl = `/api/v1/policies/pdfs/${encodeURIComponent(filename)}`;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/60 p-4">
      <div className="flex h-[88vh] w-full max-w-5xl flex-col overflow-hidden rounded-xl bg-white shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-200 bg-slate-50 px-4 py-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <FileText className="h-5 w-5 shrink-0 text-teal-700" />
            <div className="min-w-0">
              <div className="truncate text-sm font-semibold text-slate-900">
                {title || filename}
              </div>
              {articleSection && (
                <div className="text-xs text-slate-600">Bagian rujukan: {articleSection}</div>
              )}
            </div>
          </div>
          <div className="flex items-center gap-2">
            <a
              href={pdfUrl}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
            >
              <ExternalLink className="h-3.5 w-3.5" />
              Tab Baru
            </a>
            <button
              onClick={onClose}
              className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-200 hover:text-slate-900"
              aria-label="Tutup PDF Viewer"
            >
              <X className="h-5 w-5" />
            </button>
          </div>
        </div>
        <div className="flex-1 bg-slate-100">
          <iframe src={pdfUrl} title={filename} className="h-full w-full border-0" />
        </div>
      </div>
    </div>
  );
}
