"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ChevronDown,
  ChevronRight,
  FileText,
  MessageSquare,
  RefreshCw,
  Upload,
} from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import {
  askFiling,
  listFilings,
  uploadFiling,
  type RagAskResponse,
  type RagDocument,
} from "@/lib/api";

export function RagPanel({
  ticker,
  apiKey,
}: {
  ticker: string;
  apiKey?: string;
}) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [documents, setDocuments] = useState<RagDocument[]>([]);
  const [selectedDocId, setSelectedDocId] = useState<string>("");
  const [question, setQuestion] = useState("");
  const [docsLoading, setDocsLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [asking, setAsking] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [answer, setAnswer] = useState<RagAskResponse | null>(null);
  const [excerptsOpen, setExcerptsOpen] = useState(false);

  const loadDocuments = useCallback(
    async (preferDocId?: string | null) => {
      setDocsLoading(true);
      setError(null);
      try {
        const res = await listFilings(ticker);
        setDocuments(res.documents);
        if (preferDocId && res.documents.some((d) => d.doc_id === preferDocId)) {
          setSelectedDocId(preferDocId);
        } else if (res.documents.length > 0) {
          setSelectedDocId((prev) =>
            res.documents.some((d) => d.doc_id === prev)
              ? prev
              : res.documents[0].doc_id
          );
        } else {
          setSelectedDocId("");
        }
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Could not load indexed documents."
        );
      } finally {
        setDocsLoading(false);
      }
    },
    [ticker]
  );

  useEffect(() => {
    setAnswer(null);
    setUploadStatus(null);
    void loadDocuments();
  }, [loadDocuments]);

  async function handleUpload() {
    if (!selectedFile) {
      setError("Please select a .pdf filing to upload.");
      return;
    }
    setUploading(true);
    setError(null);
    setUploadStatus(null);
    try {
      const res = await uploadFiling(ticker, selectedFile, apiKey);
      const statusText =
        res.status === "duplicate_skipped"
          ? `${res.filename} is already indexed (${res.mode}).`
          : `Indexed ${res.filename} (${res.page_count} pages, ${res.chunk_count} chunks, mode: ${res.mode}).`;
      setUploadStatus(statusText);
      setSelectedFile(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      await loadDocuments(res.doc_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to upload PDF.");
    } finally {
      setUploading(false);
    }
  }

  async function handleAsk() {
    if (!selectedDocId) {
      setError("Upload and select an indexed PDF document first.");
      return;
    }
    if (!question.trim()) {
      setError("Please enter a question about the selected filing.");
      return;
    }
    setAsking(true);
    setError(null);
    try {
      const res = await askFiling(ticker, selectedDocId, question.trim(), 4, apiKey);
      setAnswer(res);
      setExcerptsOpen(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to query filing.");
    } finally {
      setAsking(false);
    }
  }

  const activeDoc = documents.find((d) => d.doc_id === selectedDocId) ?? null;

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <FileText className="size-4 text-sky-500" />
            Filing Q&amp;A (Citation-Guarded RAG)
          </CardTitle>
          <CardDescription>
            Upload an earnings release or 10-K/annual report PDF for {ticker}. Uses pgvector when
            Postgres and a Gemini API key are active, or bounded in-memory keyword retrieval otherwise.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap items-center gap-3">
            <Input
              ref={fileInputRef}
              type="file"
              accept=".pdf"
              onChange={(e) => {
                setSelectedFile(e.target.files?.[0] ?? null);
                setError(null);
              }}
              className="max-w-sm cursor-pointer"
            />
            <Button
              type="button"
              onClick={() => void handleUpload()}
              disabled={uploading || !selectedFile}
            >
              <Upload className="size-3.5" />
              {uploading ? "Indexing PDF..." : "Upload PDF"}
            </Button>
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => void loadDocuments()}
              disabled={docsLoading}
            >
              <RefreshCw className="size-3.5" />
              Refresh Docs
            </Button>
          </div>

          {uploadStatus && (
            <Alert>
              <FileText className="size-4 text-emerald-500" />
              <AlertTitle>PDF Processed</AlertTitle>
              <AlertDescription>{uploadStatus}</AlertDescription>
            </Alert>
          )}

          <div className="flex flex-wrap items-center gap-3">
            {docsLoading ? (
              <Skeleton className="h-8 w-72" />
            ) : documents.length > 0 ? (
              <div className="flex flex-wrap items-center gap-2">
                <Select value={selectedDocId} onValueChange={setSelectedDocId}>
                  <SelectTrigger className="min-w-72">
                    <SelectValue placeholder="Select indexed filing" />
                  </SelectTrigger>
                  <SelectContent>
                    {documents.map((doc) => (
                      <SelectItem key={doc.doc_id} value={doc.doc_id}>
                        {doc.filename} ({doc.page_count}p · {doc.chunk_count} chunks)
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                {activeDoc && (
                  <Badge
                    variant={activeDoc.mode === "pgvector" ? "default" : "secondary"}
                  >
                    {activeDoc.mode}
                  </Badge>
                )}
              </div>
            ) : (
              <p className="text-xs text-muted-foreground">
                No filings indexed for {ticker} yet. Upload a PDF above to get started.
              </p>
            )}
          </div>

          <div className="flex flex-col gap-2 sm:flex-row">
            <Input
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  void handleAsk();
                }
              }}
              placeholder="e.g., What did management report for revenue or gross margin?"
              className="flex-1"
            />
            <Button
              type="button"
              onClick={() => void handleAsk()}
              disabled={asking || !selectedDocId || !question.trim()}
            >
              <MessageSquare className="size-3.5" />
              {asking ? "Retrieving..." : "Ask Filing"}
            </Button>
          </div>
        </CardContent>
      </Card>

      {error && (
        <Alert variant="destructive">
          <AlertCircle className="size-4" />
          <AlertTitle>Filing Q&amp;A Error</AlertTitle>
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      {asking && (
        <Card>
          <CardContent className="space-y-3 pt-4">
            <Skeleton className="h-5 w-48" />
            <Skeleton className="h-20 w-full" />
          </CardContent>
        </Card>
      )}

      {!asking && answer && (
        <Card>
          <CardHeader>
            <div className="flex flex-wrap items-center gap-2">
              <CardTitle>Filing Answer</CardTitle>
              {answer.source === "extractive_fallback" ? (
                <Badge variant="secondary">Extractive Fallback</Badge>
              ) : answer.grounded ? (
                <Badge className="bg-emerald-500/15 text-emerald-600 dark:text-emerald-400">
                  Grounded with Citations
                </Badge>
              ) : (
                <Badge variant="destructive">Insufficient Evidence</Badge>
              )}
              {answer.model && <Badge variant="outline">{answer.model}</Badge>}
            </div>
            {answer.reason && (
              <CardDescription>Fallback reason: {answer.reason}</CardDescription>
            )}
          </CardHeader>
          <CardContent className="space-y-4">
            <p className="whitespace-pre-line text-sm leading-relaxed">
              {answer.answer}
            </p>

            {answer.citations.length > 0 && (
              <div className="space-y-2 rounded-lg border bg-muted/40 p-3">
                <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                  Citations
                </p>
                <ul className="space-y-1.5 text-sm">
                  {answer.citations.map((cit, idx) => (
                    <li key={`${cit.page}-${idx}`} className="flex items-start gap-2">
                      <Badge variant="outline" className="shrink-0">
                        Page {cit.page}
                      </Badge>
                      <span className="text-muted-foreground">
                        &ldquo;{cit.quote}&rdquo;
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {answer.retrieved_chunks.length > 0 && (
              <div className="rounded-lg border">
                <button
                  type="button"
                  onClick={() => setExcerptsOpen((prev) => !prev)}
                  className="flex w-full items-center justify-between px-3 py-2 text-left text-xs font-medium text-muted-foreground hover:text-foreground"
                >
                  <span>
                    Retrieved Excerpts ({answer.retrieved_chunks.length})
                  </span>
                  {excerptsOpen ? (
                    <ChevronDown className="size-4" />
                  ) : (
                    <ChevronRight className="size-4" />
                  )}
                </button>
                {excerptsOpen && (
                  <div className="space-y-3 border-t p-3">
                    {answer.retrieved_chunks.map((chunk, idx) => (
                      <div
                        key={`${chunk.page}-${chunk.chunk_index}-${idx}`}
                        className="space-y-1 rounded-md bg-muted/30 p-2.5 text-xs"
                      >
                        <div className="flex items-center justify-between font-medium">
                          <span>Page {chunk.page}</span>
                          <span className="font-mono text-muted-foreground">
                            similarity {chunk.similarity.toFixed(3)}
                          </span>
                        </div>
                        <p className="leading-relaxed text-muted-foreground">
                          {chunk.content}
                        </p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
