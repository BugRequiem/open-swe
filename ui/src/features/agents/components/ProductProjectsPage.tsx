import { Link, useNavigate } from "@tanstack/react-router"
import { StreamProvider, useStreamContext } from "@langchain/react"
import { overrideFetchImplementation } from "@langchain/langgraph-sdk"
import { useQueryClient } from "@tanstack/react-query"
import {
  ArrowSquareOutIcon,
  CaretDownIcon,
  CaretRightIcon,
  CheckCircleIcon,
  ClipboardTextIcon,
  GitBranchIcon,
  PlusIcon,
  TrashIcon,
  XCircleIcon,
} from "@phosphor-icons/react"
import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import type { FormEvent, ReactNode } from "react"

import type {
  ProductApproval,
  ProductAgentThread,
  ProductDocument,
  ProductEngineeringTask,
  ProductFeature,
  ProductProjectDetail,
  ProductProjectSummary,
  ProductUploadedDocument,
} from "@/features/agents/lib/api"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Skeleton } from "@/components/ui/skeleton"
import { Textarea } from "@/components/ui/textarea"
import {
  useCancelAgentThread,
  useCreateProductProject,
  useCreateProductThread,
  useDeleteProductProject,
  useDeleteProductUpload,
  useProductApprovalDecision,
  useProductProject,
  useProductProjects,
  useSendProductProjectMessage,
  useUploadProductDocument,
  productProjectKeys,
} from "@/features/agents/lib/queries"
import { Messages } from "@/features/agents/components/messages"
import { agentsApi } from "@/features/agents/lib/api"
import { streamMessagesToUi } from "@/features/agents/lib/streamMessagesToUi"
import { messageArrivalTimestamp } from "@/features/agents/lib/messageTimestamps"
import { cn } from "@/lib/utils"
import type { Message, QueuedThreadMessage } from "@/features/agents/lib/types"

const APPROVAL_LABELS: Record<string, string> = {
  requirements_scope: "Requirements",
  architecture_design: "Architecture",
  feature_breakdown: "Feature Breakdown",
  tech_stack: "Tech Stack",
  architecture_stack: "Tech Stack",
  feature_design: "Feature Design",
  feature_designs: "Feature Designs",
  frontend_design: "Frontend Design",
  engineering_dispatch: "Engineering Dispatch",
}

const PRODUCT_ASSISTANT_ID = "product"
const MAX_UPLOAD_BYTES = 1_000_000
type ProductWorkspaceTab = "chat" | "workspace"

const dashboardFetch: typeof fetch = (input, init) =>
  fetch(input, { ...init, credentials: "include" })
overrideFetchImplementation(dashboardFetch)

function toAbsoluteApiUrl(url: string): string {
  if (/^https?:\/\//.test(url)) return url
  if (typeof window !== "undefined") {
    return `${window.location.origin}${url.startsWith("/") ? "" : "/"}${url}`
  }
  return url
}

function productProjectStreamApiUrl(projectId: string): string {
  return toAbsoluteApiUrl(
    `${agentsApi.langGraphApiUrl}/product-projects/${encodeURIComponent(projectId)}`
  )
}

function formatDate(value?: string | null) {
  if (!value) return "Never"
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return date.toLocaleString()
}

function statusClass(status?: string | null) {
  if (status === "approved" || status === "merged" || status === "completed") {
    return "border-[var(--ui-success)]/30 bg-[var(--ui-success)]/10 text-[var(--ui-success)]"
  }
  if (status === "pending" || status === "planning" || status === "running") {
    return "border-[var(--ui-accent)]/30 bg-[var(--ui-accent-bubble)] text-[var(--ui-accent)]"
  }
  if (status === "rejected" || status === "blocked" || status === "failed") {
    return "border-[var(--ui-danger)]/30 bg-[var(--ui-danger)]/10 text-[var(--ui-danger)]"
  }
  return "border-[var(--ui-border)] bg-[var(--ui-panel-2)] text-[var(--ui-text-muted)]"
}

function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onerror = () => reject(reader.error ?? new Error("Failed to read file."))
    reader.onload = () => {
      const value = String(reader.result ?? "")
      const commaIndex = value.indexOf(",")
      resolve(commaIndex >= 0 ? value.slice(commaIndex + 1) : value)
    }
    reader.readAsDataURL(file)
  })
}

function StatusBadge({ status }: { status?: string | null }) {
  return (
    <Badge variant="outline" className={cn("capitalize", statusClass(status))}>
      {status || "unknown"}
    </Badge>
  )
}

export function ProductProjectsPage() {
  const projects = useProductProjects()
  const createProject = useCreateProductProject()
  const navigate = useNavigate()
  const [title, setTitle] = useState("")
  const [repo, setRepo] = useState("")
  const [prompt, setPrompt] = useState("")

  const onSubmit = (event: FormEvent) => {
    event.preventDefault()
    const nextTitle = title.trim()
    const nextPrompt = prompt.trim()
    if (!nextTitle || !nextPrompt || createProject.isPending) return
    createProject.mutate(
      {
        title: nextTitle,
        prompt: nextPrompt,
        repo: repo.trim() || null,
      },
      {
        onSuccess: (project) => {
          setTitle("")
          setRepo("")
          setPrompt("")
          navigate({
            to: "/agents/product/$projectId",
            params: { projectId: project.projectId },
          })
        },
      }
    )
  }

  return (
    <main className="flex min-w-0 flex-1 flex-col overflow-y-auto px-6 py-8">
      <div className="mx-auto flex w-full max-w-5xl flex-col gap-6">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h1 className="font-heading text-base font-medium text-[var(--ui-text)]">
              Product Projects
            </h1>
            <p className="text-xs text-[var(--ui-text-muted)]">
              Shape requirements, design features, and hand approved work to the coding agent.
            </p>
          </div>
        </div>

        <form
          onSubmit={onSubmit}
          className="grid gap-3 rounded-lg border border-[var(--ui-border)] bg-[var(--ui-panel)] p-4 lg:grid-cols-[minmax(0,1fr)_minmax(18rem,24rem)]"
        >
          <div className="flex flex-col gap-3">
            <div className="grid gap-3 sm:grid-cols-2">
              <label className="flex flex-col gap-1 text-xs text-[var(--ui-text-muted)]">
                Title
                <Input
                  value={title}
                  onChange={(event) => setTitle(event.target.value)}
                  placeholder="Customer portal redesign"
                  className="h-8"
                />
              </label>
              <label className="flex flex-col gap-1 text-xs text-[var(--ui-text-muted)]">
                Repository
                <Input
                  value={repo}
                  onChange={(event) => setRepo(event.target.value)}
                  placeholder="owner/repo, optional"
                  className="h-8"
                />
              </label>
            </div>
            <label className="flex flex-col gap-1 text-xs text-[var(--ui-text-muted)]">
              Initial context
              <Textarea
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                placeholder="Optional notes. You can start the Product Agent conversation after creating the project."
                className="min-h-28"
              />
            </label>
          </div>
          <div className="flex flex-col justify-between gap-3 rounded-md bg-[var(--ui-panel-2)] p-3">
            <div className="text-xs text-[var(--ui-text-muted)]">
              Create the workspace first. Product Agent starts only when you send a message in the project chat.
            </div>
            {createProject.error && (
              <p className="text-xs text-[var(--ui-danger)]">
                {createProject.error.message}
              </p>
            )}
            <Button
              type="submit"
              size="lg"
              disabled={!title.trim() || createProject.isPending}
              className="self-start"
            >
              <PlusIcon className="size-4" />
              {createProject.isPending ? "Creating..." : "Create project"}
            </Button>
          </div>
        </form>

        <div className="flex flex-col gap-1">
          {projects.isLoading ? (
            <>
              <Skeleton className="h-14 w-full" />
              <Skeleton className="h-14 w-full" />
            </>
          ) : projects.data?.length ? (
            projects.data.map((project) => (
              <ProjectRow key={project.projectId} project={project} />
            ))
          ) : (
            <div className="rounded-lg border border-dashed border-[var(--ui-border)] p-8 text-center text-xs text-[var(--ui-text-muted)]">
              No product projects yet.
            </div>
          )}
        </div>
      </div>
    </main>
  )
}

function ProjectRow({ project }: { project: ProductProjectSummary }) {
  const deleteProject = useDeleteProductProject()
  const pendingApprovals = Object.values(project.approvals ?? {}).filter(
    (approval) => approval.status === "pending"
  ).length
  const isDeleting =
    deleteProject.isPending && deleteProject.variables === project.projectId

  const onDelete = () => {
    if (isDeleting) return
    const confirmed = window.confirm(
      `Delete product project "${project.title}"? This removes product planning data only and does not delete repository code.`
    )
    if (confirmed) deleteProject.mutate(project.projectId)
  }

  return (
    <div
      className={cn(
        "group grid gap-2 rounded-lg border border-transparent transition-colors hover:border-[var(--ui-border)] hover:bg-[var(--ui-sidebar-hover)] sm:grid-cols-[minmax(0,1fr)_auto]",
        isDeleting && "opacity-50"
      )}
    >
      <Link
        to="/agents/product/$projectId"
        params={{ projectId: project.projectId }}
        className="min-w-0 px-3 py-2"
      >
        <div className="flex min-w-0 items-center gap-2">
          <ClipboardTextIcon className="size-4 shrink-0 text-[var(--ui-text-dim)]" />
          <p className="truncate text-sm text-[var(--ui-text)]">
            {project.title}
          </p>
        </div>
        <p className="mt-0.5 truncate text-[11px] text-[var(--ui-text-dim)]">
          {project.repo || "no repo"} / {project.currentPhase || "intake"} / updated {formatDate(project.updatedAt)}
        </p>
      </Link>
      <div className="flex items-center gap-2 px-3 pb-2 sm:justify-end sm:py-2 sm:pl-0">
        {pendingApprovals > 0 && (
          <Badge variant="outline" className={statusClass("pending")}>
            {pendingApprovals} pending
          </Badge>
        )}
        <StatusBadge status={project.status} />
        <button
          type="button"
          aria-label="Delete product project"
          title="Delete product project"
          onClick={onDelete}
          disabled={isDeleting}
          className="flex size-6 shrink-0 items-center justify-center rounded text-[var(--ui-text-dim)] hover:bg-[var(--ui-panel-2)] hover:text-[var(--ui-danger)] disabled:pointer-events-none disabled:opacity-50"
        >
          <TrashIcon className="size-4" />
        </button>
      </div>
    </div>
  )
}

export function ProductProjectDetailPage({ projectId }: { projectId: string }) {
  const project = useProductProject(projectId)
  const deleteProject = useDeleteProductProject()
  const [activeDocKey, setActiveDocKey] = useState<string | null>(null)
  const [activeTab, setActiveTab] = useState<ProductWorkspaceTab>("chat")
  const [chatDraft, setChatDraft] = useState("")
  const [approvalThreadId, setApprovalThreadId] = useState<string | null>(null)

  const documents = project.data?.documents ?? []
  const activeDocument = useMemo(() => {
    if (documents.length === 0) return null
    return (
      documents.find((doc) => documentKey(doc) === activeDocKey) ?? documents[0]
    )
  }, [activeDocKey, documents])

  if (project.isLoading) {
    return (
      <main className="flex min-w-0 flex-1 flex-col overflow-y-auto px-6 py-8">
        <div className="mx-auto flex w-full max-w-6xl flex-col gap-4">
          <Skeleton className="h-16 w-full" />
          <Skeleton className="h-80 w-full" />
        </div>
      </main>
    )
  }

  if (!project.data) {
    return (
      <main className="flex min-w-0 flex-1 items-center justify-center p-6">
        <p className="text-xs text-[var(--ui-text-muted)]">Product project not found.</p>
      </main>
    )
  }

  const data = project.data
  const onDeleteProject = () => {
    if (deleteProject.isPending) return
    const confirmed = window.confirm(
      `Delete product project "${data.title}"? This removes product planning data only and does not delete repository code.`
    )
    if (confirmed) deleteProject.mutate(projectId)
  }

  return (
    <main className="flex min-w-0 flex-1 flex-col overflow-y-auto px-6 py-8">
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="mb-2 flex flex-wrap items-center gap-2">
              <StatusBadge status={data.status} />
              <StatusBadge status={data.currentPhase} />
              {data.repo && (
                <Badge variant="outline" className="border-[var(--ui-border)]">
                  <GitBranchIcon className="size-3" />
                  {data.repo}
                </Badge>
              )}
            </div>
            <h1 className="font-heading text-base font-medium text-[var(--ui-text)]">
              {data.title}
            </h1>
            <p className="text-xs text-[var(--ui-text-muted)]">
              Updated {formatDate(data.updatedAt)}
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <Link
              to="/agents/product"
              className="inline-flex h-6 items-center rounded-md border border-[var(--ui-border)] px-2 text-xs font-medium text-[var(--ui-text)] hover:bg-[var(--ui-sidebar-hover)]"
            >
              All projects
            </Link>
            <Button
              type="button"
              variant="destructive"
              size="sm"
              onClick={onDeleteProject}
              disabled={deleteProject.isPending}
            >
              <TrashIcon className="size-3" />
              {deleteProject.isPending ? "Deleting..." : "Delete"}
            </Button>
          </div>
        </div>

        <div className="flex border-b border-[var(--ui-border)]">
          <ProductTabButton
            active={activeTab === "chat"}
            onClick={() => setActiveTab("chat")}
          >
            Discussion
          </ProductTabButton>
          <ProductTabButton
            active={activeTab === "workspace"}
            onClick={() => setActiveTab("workspace")}
          >
            Planning Artifacts
          </ProductTabButton>
        </div>

        <ProductApprovalSteps
          projectId={data.projectId}
          threadId={approvalThreadId || data.lastThreadId}
          approvals={data.approvals ?? {}}
          onRequestChanges={(approvalKey) => {
            setActiveTab("chat")
            setChatDraft(
              `Please revise ${APPROVAL_LABELS[approvalKey] ?? approvalKey} based on these changes:\n`
            )
          }}
        />

        {activeTab === "chat" ? (
          <section className="grid h-[calc(100vh-18rem)] min-h-[34rem] max-h-[calc(100vh-18rem)] min-w-0 gap-4 lg:grid-cols-[minmax(0,1fr)_18rem]">
            <ProductProjectChat
              project={data}
              draft={chatDraft}
              setDraft={setChatDraft}
              onSelectedThreadChange={setApprovalThreadId}
            />
            <UploadedDocumentsPanel project={data} />
          </section>
        ) : (
          <ProductWorkspaceArtifacts
            documents={documents}
            activeDocument={activeDocument}
            activeDocKey={activeDocKey}
            setActiveDocKey={setActiveDocKey}
            features={data.features ?? []}
            engineeringTasks={data.engineeringTasks ?? []}
          />
        )}
      </div>
    </main>
  )
}

function ProductTabButton({
  active,
  onClick,
  children,
}: {
  active: boolean
  onClick: () => void
  children: ReactNode
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={cn(
        "border-b-2 px-3 py-2 text-xs font-medium transition-colors",
        active
          ? "border-[var(--ui-accent)] text-[var(--ui-text)]"
          : "border-transparent text-[var(--ui-text-muted)] hover:text-[var(--ui-text)]"
      )}
    >
      {children}
    </button>
  )
}

function ProductProjectChat({
  project,
  draft,
  setDraft,
  onSelectedThreadChange,
}: {
  project: ProductProjectDetail
  draft: string
  setDraft: (value: string) => void
  onSelectedThreadChange: (threadId: string | null) => void
}) {
  const queryClient = useQueryClient()
  const projectIdRef = useRef(project.projectId)
  projectIdRef.current = project.projectId
  const threads = project.productThreads ?? []
  const defaultThreadId =
    project.lastThreadId || threads[threads.length - 1]?.thread_id || null
  const [selectedThreadId, setSelectedThreadId] = useState<string | null>(
    defaultThreadId
  )
  const [loadingThreadId, setLoadingThreadId] = useState<string | null>(null)
  const loadingStartedAtRef = useRef(0)
  const createThread = useCreateProductThread(project.projectId)

  const selectThread = (threadId: string | null) => {
    if (threadId && threadId !== selectedThreadId) {
      loadingStartedAtRef.current = Date.now()
      setLoadingThreadId(threadId)
    }
    setSelectedThreadId(threadId)
  }

  const completeThreadLoading = (threadId: string) => {
    if (loadingThreadId !== threadId) return
    const elapsed = Date.now() - loadingStartedAtRef.current
    const remaining = Math.max(0, 180 - elapsed)
    window.setTimeout(() => {
      setLoadingThreadId((current) => (current === threadId ? null : current))
    }, remaining)
  }

  useEffect(() => {
    if (selectedThreadId && threads.some((thread) => thread.thread_id === selectedThreadId)) {
      return
    }
    selectThread(defaultThreadId)
  }, [defaultThreadId, selectedThreadId, threads])

  useEffect(() => {
    onSelectedThreadChange(selectedThreadId)
  }, [onSelectedThreadChange, selectedThreadId])

  useEffect(() => {
    if (threads.length > 0 || createThread.isPending) return
    createThread.mutate(
      { title: "Product discussion 1" },
      {
        onSuccess: (nextProject) => {
          selectThread(nextProject.threadId ?? nextProject.lastThreadId ?? null)
        },
      }
    )
  }, [createThread, threads.length])

  const selectedThread = threads.find(
    (thread) => thread.thread_id === selectedThreadId
  )
  const refreshProject = useCallback(() => {
    void queryClient.invalidateQueries({
      queryKey: productProjectKeys.detail(projectIdRef.current),
    })
  }, [queryClient])

  const onNewThread = () => {
    createThread.mutate(
      { title: `Product discussion ${threads.length + 1}` },
      {
        onSuccess: (nextProject) => {
          selectThread(nextProject.threadId ?? nextProject.lastThreadId ?? null)
        },
      }
    )
  }

  return (
    <div className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden rounded-lg border border-[var(--ui-border)] bg-[var(--ui-panel)]">
      <div className="grid min-h-0 flex-1 overflow-hidden lg:grid-cols-[12rem_minmax(0,1fr)]">
        <ProductThreadList
          threads={threads}
          selectedThreadId={selectedThreadId}
          creating={createThread.isPending}
          onSelect={selectThread}
          onNewThread={onNewThread}
        />
        <div className="flex min-h-0 min-w-0 flex-col overflow-hidden">
          <div className="shrink-0 border-b border-[var(--ui-border)] px-4 py-3">
            <h2 className="font-heading text-sm font-medium text-[var(--ui-text)]">
              {selectedThread?.title || "Product Chat"}
            </h2>
            <p className="text-[11px] text-[var(--ui-text-dim)]">
              Discuss requirements, scope, design, and implementation batches.
            </p>
          </div>
          {selectedThreadId ? (
            <StreamProvider
              key={selectedThreadId}
              apiUrl={productProjectStreamApiUrl(project.projectId)}
              assistantId={PRODUCT_ASSISTANT_ID}
              fetch={dashboardFetch}
              threadId={selectedThreadId}
              onCompleted={refreshProject}
            >
              <ProductChatStreamBody
                thread={selectedThread}
                threadId={selectedThreadId}
                projectId={project.projectId}
                onProjectRefresh={refreshProject}
                forceHydrating={loadingThreadId === selectedThreadId}
                onHydrated={() => completeThreadLoading(selectedThreadId)}
                draft={draft}
                setDraft={setDraft}
              />
            </StreamProvider>
          ) : (
            <ProductChatPreStart />
          )}
        </div>
      </div>
    </div>
  )
}

function ProductThreadList({
  threads,
  selectedThreadId,
  creating,
  onSelect,
  onNewThread,
}: {
  threads: Array<ProductAgentThread>
  selectedThreadId: string | null
  creating: boolean
  onSelect: (threadId: string) => void
  onNewThread: () => void
}) {
  return (
    <aside className="flex min-h-0 flex-col border-b border-[var(--ui-border)] bg-[var(--ui-panel-2)] lg:border-r lg:border-b-0">
      <div className="flex items-center justify-between gap-2 border-b border-[var(--ui-border)] px-3 py-2">
        <span className="text-xs font-medium text-[var(--ui-text)]">Threads</span>
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={creating}
          onClick={onNewThread}
        >
          <PlusIcon className="size-3" />
          New
        </Button>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto p-2">
        {threads.length === 0 ? (
          <p className="px-2 py-6 text-center text-[11px] text-[var(--ui-text-muted)]">
            No product conversations yet.
          </p>
        ) : (
          <div className="flex flex-col gap-1">
            {threads.map((thread, index) => (
              <button
                key={thread.thread_id}
                type="button"
                onClick={() => onSelect(thread.thread_id)}
                className={cn(
                  "rounded-md px-2 py-1.5 text-left text-xs transition-colors",
                  selectedThreadId === thread.thread_id
                    ? "bg-[var(--ui-accent-bubble)] text-[var(--ui-text)]"
                    : "text-[var(--ui-text-muted)] hover:bg-[var(--ui-sidebar-hover)]"
                )}
              >
                <span className="block truncate">
                  {thread.title || `Product discussion ${index + 1}`}
                </span>
                <span className="block text-[10px] text-[var(--ui-text-dim)]">
                  {formatDate(thread.updated_at)}
                </span>
              </button>
            ))}
          </div>
        )}
      </div>
    </aside>
  )
}

function messageText(message: Message): string {
  return message.chunks
    .map((chunk) => (chunk.kind === "text" ? chunk.text : ""))
    .join("\n")
    .trim()
}

function visibleQueuedMessages(
  queuedMessages: Array<QueuedThreadMessage> | undefined,
  messages: Array<Message>
): Array<QueuedThreadMessage> {
  const queued = queuedMessages ?? []
  if (queued.length === 0) return queued

  const userMessages = messages
    .filter((message) => message.author === "user")
    .map((message) => ({
      text: messageText(message),
      timestamp: Date.parse(message.timestamp),
      consumed: false,
    }))

  return queued.filter((queuedMessage) => {
    const queuedText = queuedMessage.content.trim()
    if (!queuedText) return true
    const match = userMessages.find((message) => {
      if (message.consumed || !message.text.includes(queuedText)) return false
      if (!Number.isFinite(message.timestamp)) return true
      return message.timestamp >= queuedMessage.createdAt - 1000
    })
    if (!match) return true
    match.consumed = true
    return false
  })
}

function ProductChatStreamBody({
  thread,
  threadId,
  projectId,
  onProjectRefresh,
  forceHydrating,
  onHydrated,
  draft,
  setDraft,
}: {
  thread?: ProductAgentThread
  threadId: string
  projectId: string
  onProjectRefresh: () => void
  forceHydrating: boolean
  onHydrated: () => void
  draft: string
  setDraft: (value: string) => void
}) {
  const stream = useStreamContext()
  const cancelThread = useCancelAgentThread(threadId)
  const [stopping, setStopping] = useState(false)
  const messages = stream
    ? streamMessagesToUi(
        stream.messages,
        stream.toolCalls,
        stream.subagents,
        messageArrivalTimestamp
      )
    : []
  const isStreaming = Boolean(stream?.isLoading)
  const isThreadLoading = Boolean(stream?.isThreadLoading)
  const queuedMessages = useMemo(
    () => visibleQueuedMessages(thread?.queuedMessages, messages),
    [messages, thread?.queuedMessages]
  )
  const hasConversation = messages.length > 0 || queuedMessages.length > 0
  const showHydrating = forceHydrating || isThreadLoading
  const wasStreamingRef = useRef(false)

  useEffect(() => {
    if (!forceHydrating || isThreadLoading) return
    onHydrated()
  }, [forceHydrating, isThreadLoading, messages.length, onHydrated, queuedMessages.length])

  useEffect(() => {
    if (!isStreaming) {
      if (wasStreamingRef.current) {
        wasStreamingRef.current = false
        onProjectRefresh()
      }
      return
    }
    wasStreamingRef.current = true
    onProjectRefresh()
    const interval = window.setInterval(onProjectRefresh, 2000)
    return () => window.clearInterval(interval)
  }, [isStreaming, onProjectRefresh])

  const onStop = async () => {
    if (!stream || stopping) return
    setStopping(true)
    try {
      await stream.stop()
      await cancelThread.mutateAsync()
    } finally {
      setStopping(false)
    }
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <div className="flex min-h-0 flex-1 overflow-hidden">
        {showHydrating ? (
          <div className="flex h-full w-full flex-col gap-4 p-5">
            <div className="mx-auto flex w-full max-w-3xl flex-col gap-4">
              <Skeleton className="h-10 w-2/3" />
              <Skeleton className="h-24 w-full" />
              <Skeleton className="ml-auto h-10 w-1/2" />
              <Skeleton className="h-16 w-5/6" />
            </div>
          </div>
        ) : hasConversation ? (
          <Messages
            messages={messages}
            queuedMessages={queuedMessages}
            isStreaming={isStreaming}
            streamIsLoading={isStreaming}
            isThinking={isStreaming}
            settingUpSandbox={false}
            contentWidthClass="max-w-3xl"
          />
        ) : (
          <div className="flex h-full items-center justify-center px-6 text-center text-xs text-[var(--ui-text-muted)]">
            Send the first message when you are ready for Product Agent to clarify requirements.
          </div>
        )}
      </div>
      <ProductChatComposer
        projectId={projectId}
        threadId={threadId}
        draft={draft}
        setDraft={setDraft}
        isStreaming={isStreaming}
        stopping={stopping || cancelThread.isPending}
        onStop={onStop}
      />
    </div>
  )
}

function ProductChatComposer({
  projectId,
  threadId,
  draft,
  setDraft,
  isStreaming = false,
  stopping = false,
  onStop,
}: {
  projectId: string
  threadId?: string | null
  draft: string
  setDraft: (value: string) => void
  isStreaming?: boolean
  stopping?: boolean
  onStop?: () => void
}) {
  const stream = useStreamContext()
  const sendMessage = useSendProductProjectMessage(projectId)

  const onSubmit = (event: FormEvent) => {
    event.preventDefault()
    const content = draft.trim()
    if (!content || sendMessage.isPending) return
    setDraft("")
    if (stream?.isLoading) {
      sendMessage.mutate(
        { content, thread_id: threadId || null },
        {
          onError: () => setDraft(content),
        }
      )
      return
    }
    void stream
      ?.submit({ messages: [{ type: "human", content }] })
      .catch(() => setDraft(content))
  }

  return (
    <form onSubmit={onSubmit} className="shrink-0 border-t border-[var(--ui-border)] p-3">
      <Textarea
        value={draft}
        onChange={(event) => setDraft(event.target.value)}
        placeholder="Ask Product Agent to clarify the requirement, analyze uploaded documents, or draft the next product artifact."
        className="min-h-20"
      />
      <div className="mt-2 flex items-center justify-between gap-2">
        <p className="text-[10px] text-[var(--ui-text-dim)]">
          Uploaded document summaries are included; Product Agent can read full text by upload id.
        </p>
        {isStreaming ? (
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={stopping}
            onClick={onStop}
          >
            <XCircleIcon className="size-3" />
            {stopping ? "Stopping..." : "Stop"}
          </Button>
        ) : (
          <Button
            type="submit"
            size="sm"
            disabled={!draft.trim() || sendMessage.isPending}
          >
            {sendMessage.isPending ? "Sending..." : "Send"}
          </Button>
        )}
      </div>
      {sendMessage.error && (
        <p className="mt-2 text-xs text-[var(--ui-danger)]">
          {sendMessage.error.message}
        </p>
      )}
    </form>
  )
}

function ProductChatPreStart() {
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex flex-1 items-center justify-center px-6 text-center text-xs text-[var(--ui-text-muted)]">
        Preparing a Product Agent conversation...
      </div>
    </div>
  )
}

function ProductApprovalSteps({
  projectId,
  threadId,
  approvals,
  onRequestChanges,
}: {
  projectId: string
  threadId: string | null
  approvals: Record<string, ProductApproval>
  onRequestChanges: (approvalKey: string) => void
}) {
  const decision = useProductApprovalDecision(projectId)
  const entries = Object.entries(approvals)

  return (
    <div className="shrink-0 border-b border-[var(--ui-border)] bg-[var(--ui-panel-2)] px-4 py-3">
      {entries.length === 0 ? (
        <div className="text-xs text-[var(--ui-text-muted)]">
          No approval gates yet.
        </div>
      ) : (
        <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-3">
          {entries.map(([approvalKey, approval], index) => (
            <ApprovalStep
              key={approvalKey}
              approvalKey={approvalKey}
              approval={approval}
              index={index}
              isLast={index === entries.length - 1}
              disabled={decision.isPending}
              error={decision.error?.message}
              onApprove={() =>
                decision.mutate({
                  approvalKey,
                  body: { approved: true, continue_run: true, thread_id: threadId },
                })
              }
              onReject={() =>
                decision.mutate({
                  approvalKey,
                  body: { approved: false },
                })
              }
              onRequestChanges={() => onRequestChanges(approvalKey)}
            />
          ))}
        </div>
      )}
    </div>
  )
}

function ApprovalStep({
  approvalKey,
  approval,
  index,
  isLast,
  disabled,
  error,
  onApprove,
  onReject,
  onRequestChanges,
}: {
  approvalKey: string
  approval: ProductApproval
  index: number
  isLast: boolean
  disabled: boolean
  error?: string
  onApprove: () => void
  onReject: () => void
  onRequestChanges: () => void
}) {
  const status = approval.status || "pending"
  const done = status === "approved"
  const failed = status === "rejected"
  const pending = status === "pending"

  return (
    <div className="group relative flex items-center gap-2">
      <button
        type="button"
        className="flex items-center gap-2 rounded-md px-1 py-0.5 text-left"
      >
        <span
          className={cn(
            "flex size-5 shrink-0 items-center justify-center rounded-full border text-[10px] font-medium",
            done && "border-[var(--ui-success)] bg-[var(--ui-success)] text-white",
            pending && "border-[var(--ui-accent)] bg-[var(--ui-accent-bubble)] text-[var(--ui-accent)]",
            failed && "border-[var(--ui-danger)] bg-[var(--ui-danger)] text-white",
            !done && !pending && !failed && "border-[var(--ui-border)] bg-[var(--ui-panel)] text-[var(--ui-text-muted)]"
          )}
        >
          {done ? (
            <CheckCircleIcon className="size-3" />
          ) : failed ? (
            <XCircleIcon className="size-3" />
          ) : (
            index + 1
          )}
        </span>
        <span className="max-w-[9rem] truncate text-xs font-medium text-[var(--ui-text)]">
          {APPROVAL_LABELS[approvalKey] ?? approvalKey}
        </span>
      </button>
      {!isLast && <span className="h-px w-6 bg-[var(--ui-border)]" />}
      <div className="pointer-events-auto absolute top-7 left-0 z-30 hidden w-72 rounded-md border border-[var(--ui-border)] bg-[var(--ui-panel)] p-3 text-xs shadow-xl group-hover:block group-focus-within:block">
        <div className="mb-2 flex items-start justify-between gap-2">
          <p className="font-medium text-[var(--ui-text)]">
            {APPROVAL_LABELS[approvalKey] ?? approvalKey}
          </p>
          <StatusBadge status={status} />
        </div>
        <p className="text-[11px] leading-relaxed text-[var(--ui-text-muted)]">
          {approval.summary || "Awaiting decision."}
        </p>
        <p className="mt-2 text-[10px] text-[var(--ui-text-dim)]">
          {pending
            ? `Requested ${formatDate(approval.requested_at ?? approval.requestedAt)}`
            : `Decided ${formatDate(approval.decided_at ?? approval.decidedAt)}`}
        </p>
        {pending && (
          <div className="pointer-events-auto mt-3 flex flex-wrap gap-2">
            <Button type="button" size="sm" disabled={disabled} onClick={onApprove}>
              <CheckCircleIcon className="size-3" />
              Approve
            </Button>
            <Button type="button" size="sm" variant="outline" disabled={disabled} onClick={onRequestChanges}>
              Request changes
            </Button>
            <Button type="button" size="sm" variant="outline" disabled={disabled} onClick={onReject}>
              <XCircleIcon className="size-3" />
              Reject
            </Button>
          </div>
        )}
        {error && <p className="mt-2 text-[11px] text-[var(--ui-danger)]">{error}</p>}
      </div>
    </div>
  )
}

function UploadedDocumentsPanel({ project }: { project: ProductProjectDetail }) {
  const uploadDocument = useUploadProductDocument(project.projectId)
  const [error, setError] = useState<string | null>(null)
  const uploads = project.uploadedDocuments ?? []

  const onFiles = async (files: FileList | null) => {
    setError(null)
    if (!files || files.length === 0) return
    for (const file of Array.from(files)) {
      if (file.size > MAX_UPLOAD_BYTES) {
        setError(`${file.name} is larger than 1 MB.`)
        continue
      }
      try {
        const dataBase64 = await fileToBase64(file)
        await uploadDocument.mutateAsync({
          file_name: file.name,
          data_base64: dataBase64,
          mime_type: file.type || null,
          size: file.size,
        })
      } catch (err) {
        setError(err instanceof Error ? err.message : `Failed to upload ${file.name}.`)
      }
    }
  }

  return (
    <aside className="flex min-h-[30rem] flex-col rounded-lg border border-[var(--ui-border)] bg-[var(--ui-panel)] p-3">
      <div className="mb-3">
        <h2 className="font-heading text-sm font-medium text-[var(--ui-text)]">
          Uploaded Documents
        </h2>
        <p className="text-[11px] text-[var(--ui-text-dim)]">
          Text, Markdown, JSON, CSV, PDF, and DOCX files up to 1 MB.
        </p>
      </div>
      <label className="mb-3 flex cursor-pointer items-center justify-center rounded-md border border-dashed border-[var(--ui-border)] px-3 py-4 text-center text-xs text-[var(--ui-text-muted)] hover:bg-[var(--ui-sidebar-hover)]">
        <input
          type="file"
          multiple
          className="sr-only"
          onChange={(event) => void onFiles(event.target.files)}
        />
        {uploadDocument.isPending ? "Uploading..." : "Upload documents"}
      </label>
      {error && <p className="mb-2 text-xs text-[var(--ui-danger)]">{error}</p>}
      <div className="min-h-0 flex-1 overflow-y-auto">
        {uploads.length === 0 ? (
          <p className="py-6 text-center text-xs text-[var(--ui-text-muted)]">
            No uploaded documents yet.
          </p>
        ) : (
          <div className="flex flex-col gap-2">
            {uploads.map((upload) => (
              <UploadedDocumentRow
                key={upload.upload_id}
                projectId={project.projectId}
                upload={upload}
              />
            ))}
          </div>
        )}
      </div>
    </aside>
  )
}

function UploadedDocumentRow({
  projectId,
  upload,
}: {
  projectId: string
  upload: ProductUploadedDocument
}) {
  const deleteUpload = useDeleteProductUpload(projectId)

  return (
    <div className="flex items-start gap-2 rounded-md border border-[var(--ui-border)] bg-[var(--ui-bg)] p-2">
      <div className="min-w-0 flex-1">
        <p className="truncate text-xs font-medium text-[var(--ui-text)]">
          {upload.file_name}
        </p>
        <p className="mt-0.5 text-[10px] text-[var(--ui-text-dim)]">
          {upload.content_type || upload.mime_type || "text"} / {upload.size ?? upload.content?.length ?? 0} bytes
          {upload.parse_status && ` / ${upload.parse_status}`}
        </p>
        {upload.summary && (
          <p className="mt-1 line-clamp-2 text-[10px] text-[var(--ui-text-muted)]">
            {upload.summary}
          </p>
        )}
      </div>
      <button
        type="button"
        aria-label="Delete uploaded document"
        title="Delete uploaded document"
        disabled={deleteUpload.isPending}
        onClick={() => deleteUpload.mutate(upload.upload_id)}
        className="flex size-5 shrink-0 items-center justify-center rounded text-[var(--ui-text-dim)] hover:bg-[var(--ui-panel-2)] hover:text-[var(--ui-danger)] disabled:pointer-events-none disabled:opacity-50"
      >
        <TrashIcon className="size-3.5" />
      </button>
    </div>
  )
}

function ProductWorkspaceArtifacts({
  documents,
  activeDocument,
  activeDocKey,
  setActiveDocKey,
  features,
  engineeringTasks,
}: {
  documents: Array<ProductDocument>
  activeDocument: ProductDocument | null
  activeDocKey: string | null
  setActiveDocKey: (key: string) => void
  features: Array<ProductFeature>
  engineeringTasks: Array<ProductEngineeringTask>
}) {
  const { featureDocuments, otherDocuments } = useMemo(
    () => splitFeatureDocuments(documents),
    [documents]
  )
  const [collapsedDocGroups, setCollapsedDocGroups] = useState<Record<string, boolean>>({})

  const toggleDocGroup = (label: string) => {
    setCollapsedDocGroups((prev) => ({ ...prev, [label]: !prev[label] }))
  }

  return (
    <div className="flex min-w-0 flex-col gap-4">
      <section className="grid min-h-[32rem] gap-4 lg:grid-cols-[17rem_minmax(0,1fr)]">
        <div className="rounded-lg border border-[var(--ui-border)] bg-[var(--ui-panel)] p-3">
          <h2 className="mb-3 font-heading text-sm font-medium text-[var(--ui-text)]">
            Documents
          </h2>
          {documents.length === 0 ? (
            <p className="text-xs text-[var(--ui-text-muted)]">
              No documents have been persisted yet.
            </p>
          ) : (
            <div className="flex max-h-[34rem] flex-col gap-3 overflow-y-auto pr-1">
              <div className="flex flex-col gap-1">
                {otherDocuments.map((doc) => {
                  const key = documentKey(doc)
                  return (
                    <ProductDocumentButton
                      key={key}
                      document={doc}
                      active={(activeDocKey || documentKey(activeDocument)) === key}
                      onClick={() => setActiveDocKey(key)}
                    />
                  )
                })}
              </div>
              {featureDocuments.length > 0 && (
                <div>
                  <button
                    type="button"
                    onClick={() => toggleDocGroup("Feature Designs")}
                    className="mb-1 flex w-full items-center justify-between rounded px-2 py-1 text-left text-[10px] font-medium tracking-wide text-[var(--ui-text-dim)] uppercase hover:bg-[var(--ui-sidebar-hover)]"
                  >
                    <span className="flex min-w-0 items-center gap-1">
                      {collapsedDocGroups["Feature Designs"] ? (
                        <CaretRightIcon className="size-3 shrink-0" />
                      ) : (
                        <CaretDownIcon className="size-3 shrink-0" />
                      )}
                      <span className="truncate">Feature Designs</span>
                    </span>
                    <span>{featureDocuments.length}</span>
                  </button>
                  {!collapsedDocGroups["Feature Designs"] && (
                    <div className="flex flex-col gap-1">
                      {featureDocuments.map((doc) => {
                        const key = documentKey(doc)
                        return (
                          <ProductDocumentButton
                            key={key}
                            document={doc}
                            active={(activeDocKey || documentKey(activeDocument)) === key}
                            onClick={() => setActiveDocKey(key)}
                          />
                        )
                      })}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
        <div className="min-w-0 rounded-lg border border-[var(--ui-border)] bg-[var(--ui-panel)]">
          {activeDocument ? (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--ui-border)] px-4 py-3">
                <div>
                  <h2 className="font-heading text-sm font-medium text-[var(--ui-text)]">
                    {documentTitle(activeDocument)}
                  </h2>
                  <p className="text-[11px] text-[var(--ui-text-dim)]">
                    {documentKey(activeDocument)} / updated {formatDate(activeDocument.updated_at)}
                  </p>
                </div>
                <StatusBadge
                  status={`v${activeDocument.current_version ?? activeDocument.version ?? 1}`}
                />
              </div>
              <pre className="max-h-[34rem] overflow-auto whitespace-pre-wrap p-4 font-mono text-[11px] leading-relaxed text-[var(--ui-text)]">
                {activeDocument.content}
              </pre>
            </>
          ) : (
            <div className="flex h-full items-center justify-center p-8 text-xs text-[var(--ui-text-muted)]">
              Select a document.
            </div>
          )}
        </div>
      </section>

      <DataSection title="Features">
        <FeatureTable features={features} />
      </DataSection>

      <DataSection title="Engineering Tasks">
        <EngineeringTaskTable tasks={engineeringTasks} />
      </DataSection>
    </div>
  )
}

function ProductDocumentButton({
  document,
  active,
  onClick,
}: {
  document: ProductDocument
  active: boolean
  onClick: () => void
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={cn(
        "rounded-md px-2 py-1.5 text-left text-xs transition-colors",
        active
          ? "bg-[var(--ui-accent-bubble)] text-[var(--ui-text)]"
          : "text-[var(--ui-text-muted)] hover:bg-[var(--ui-sidebar-hover)]"
      )}
    >
      <span className="block truncate">{documentTitle(document)}</span>
      <span className="block text-[10px] text-[var(--ui-text-dim)]">
        v{document.current_version ?? document.version ?? 1}
      </span>
    </button>
  )
}

function splitFeatureDocuments(documents: Array<ProductDocument>) {
  const featureDocuments: Array<ProductDocument> = []
  const otherDocuments: Array<ProductDocument> = []
  for (const document of documents) {
    if (documentKey(document).toLowerCase().startsWith("features/")) {
      featureDocuments.push(document)
    } else {
      otherDocuments.push(document)
    }
  }
  return { featureDocuments, otherDocuments }
}

function DataSection({
  title,
  children,
}: {
  title: string
  children: ReactNode
}) {
  return (
    <section className="rounded-lg border border-[var(--ui-border)] bg-[var(--ui-panel)]">
      <div className="border-b border-[var(--ui-border)] px-4 py-3">
        <h2 className="font-heading text-sm font-medium text-[var(--ui-text)]">
          {title}
        </h2>
      </div>
      <div className="overflow-x-auto p-2">{children}</div>
    </section>
  )
}

function FeatureTable({ features }: { features: Array<ProductFeature> }) {
  if (features.length === 0) {
    return (
      <p className="p-4 text-xs text-[var(--ui-text-muted)]">
        No features have been split yet.
      </p>
    )
  }

  return (
    <table className="w-full min-w-[48rem] text-left text-xs">
      <thead className="text-[10px] tracking-wide text-[var(--ui-text-dim)] uppercase">
        <tr>
          <th className="px-2 py-2 font-medium">Feature</th>
          <th className="px-2 py-2 font-medium">Status</th>
          <th className="px-2 py-2 font-medium">Depends On</th>
          <th className="px-2 py-2 font-medium">Thread</th>
          <th className="px-2 py-2 font-medium">PR</th>
        </tr>
      </thead>
      <tbody>
        {features.map((feature) => {
          const threadId = feature.engineering_thread_id ?? feature.thread_id
          return (
            <tr
              key={featureKey(feature)}
              className="border-t border-[var(--ui-border)]"
            >
              <td className="max-w-md px-2 py-2">
                <p className="font-medium text-[var(--ui-text)]">
                  {feature.title}
                </p>
                <p className="line-clamp-2 text-[11px] text-[var(--ui-text-muted)]">
                  {feature.description || feature.summary || featureKey(feature)}
                </p>
              </td>
              <td className="px-2 py-2">
                <StatusBadge status={feature.status} />
              </td>
              <td className="px-2 py-2 text-[var(--ui-text-muted)]">
                {(feature.depends_on ?? []).join(", ") || "-"}
              </td>
              <td className="px-2 py-2">
                {threadId ? (
                  <Link
                    to="/agents/$threadId"
                    params={{ threadId }}
                    className="text-[var(--ui-accent)] hover:underline"
                  >
                    open
                  </Link>
                ) : (
                  <span className="text-[var(--ui-text-dim)]">-</span>
                )}
              </td>
              <td className="px-2 py-2">
                {feature.pr_url ? (
                  <a
                    href={feature.pr_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-[var(--ui-accent)] hover:underline"
                  >
                    PR
                    <ArrowSquareOutIcon className="size-3" />
                  </a>
                ) : (
                  <span className="text-[var(--ui-text-dim)]">-</span>
                )}
              </td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}

function EngineeringTaskTable({
  tasks,
}: {
  tasks: Array<ProductEngineeringTask>
}) {
  if (tasks.length === 0) {
    return (
      <p className="p-4 text-xs text-[var(--ui-text-muted)]">
        No engineering tasks have been dispatched yet.
      </p>
    )
  }

  return (
    <table className="w-full min-w-[42rem] text-left text-xs">
      <thead className="text-[10px] tracking-wide text-[var(--ui-text-dim)] uppercase">
        <tr>
          <th className="px-2 py-2 font-medium">Task</th>
          <th className="px-2 py-2 font-medium">Feature</th>
          <th className="px-2 py-2 font-medium">Status</th>
          <th className="px-2 py-2 font-medium">Created</th>
          <th className="px-2 py-2 font-medium">Thread</th>
        </tr>
      </thead>
      <tbody>
        {tasks.map((task) => (
          <tr
            key={task.thread_id ?? task.task_id}
            className="border-t border-[var(--ui-border)]"
          >
            <td className="max-w-md px-2 py-2 text-[var(--ui-text)]">
              {task.title || task.task_id || task.thread_id}
            </td>
            <td className="px-2 py-2 text-[var(--ui-text-muted)]">
              {task.feature_key ?? task.feature_id ?? "-"}
            </td>
            <td className="px-2 py-2">
              <StatusBadge status={task.status} />
            </td>
            <td className="px-2 py-2 text-[var(--ui-text-muted)]">
              {formatDate(task.created_at)}
            </td>
            <td className="px-2 py-2">
              {task.thread_id ? (
                <Link
                  to="/agents/$threadId"
                  params={{ threadId: task.thread_id }}
                  className="text-[var(--ui-accent)] hover:underline"
                >
                  open
                </Link>
              ) : (
                <span className="text-[var(--ui-text-dim)]">-</span>
              )}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function documentKey(doc: ProductDocument | null | undefined) {
  return doc?.doc_key ?? doc?.document_key ?? ""
}

function documentTitle(doc: ProductDocument) {
  return doc.title || documentKey(doc)
}

function featureKey(feature: ProductFeature) {
  return feature.feature_key ?? feature.feature_id ?? feature.title
}
