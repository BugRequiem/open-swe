import type {
  AgentSchedule,
  AgentThread,
  ImageChunk,
  Message,
  QueuedThreadMessage,
  WorkflowPushApprovalsResponse,
} from "./types"

export type { AgentSchedule, AgentThread, Message }

export class AgentsApiError extends Error {
  constructor(
    public readonly status: number,
    message: string
  ) {
    super(message)
    this.name = "AgentsApiError"
  }
}

export interface ThreadMessageRequest {
  content: string
  images?: Array<ImageChunk>
  model_id?: string | null
  effort?: string | null
  plan_mode?: boolean
}

export interface ScheduleCreateRequest {
  prompt: string
  schedule: string
  name?: string | null
  repo?: string | null
  model_id?: string | null
  effort?: string | null
}

export interface ScheduleUpdateRequest {
  prompt?: string | null
  schedule?: string | null
  name?: string | null
  repo?: string | null
  model_id?: string | null
  effort?: string | null
  enabled?: boolean | null
}

export interface ThreadPrDiffFile {
  path: string
  previousPath: string | null
  status: "added" | "removed" | "modified" | "renamed" | string
  additions: number
  deletions: number
  originalContent: string | null
  modifiedContent: string | null
  unrenderable: boolean
}

export interface ThreadPrDiff {
  prNumber: number
  baseSha: string
  headSha: string
  truncated: boolean
  files: Array<ThreadPrDiffFile>
}

export interface ThreadRecoveryPatch {
  blob: Blob
  filename: string
}

export interface ThreadsPageParams {
  limit?: number
  offset?: number
  all?: boolean
  resolved?: boolean
  viewed?: boolean
  source?: string
  status?: string
  q?: string
}

export interface ThreadsPage {
  items: Array<AgentThread>
  total?: number
  limit: number
  offset: number
  hasMore?: boolean
}

export interface SidebarThreadsGroup {
  items: Array<AgentThread>
  limit: number
  hasMore: boolean
}

export interface SidebarThreads {
  active: SidebarThreadsGroup
  resolved: SidebarThreadsGroup
}

export interface ProductApproval {
  status?: "pending" | "approved" | "rejected" | string
  summary?: string | null
  requestedAt?: string | null
  requested_at?: string | null
  decidedAt?: string | null
  decided_at?: string | null
  decidedBy?: string | null
  decided_by?: string | null
  notes?: string | null
  [key: string]: unknown
}

export interface ProductProjectSummary {
  projectId: string
  title: string
  repo: string | null
  status: string | null
  currentPhase: string | null
  lastThreadId: string | null
  createdAt: string | null
  updatedAt: string | null
  approvals: Record<string, ProductApproval>
}

export interface ProductProjectRecord {
  project_id: string
  title: string
  owner_login?: string
  repo?: { owner: string; name: string } | null
  status?: string | null
  current_phase?: string | null
  last_thread_id?: string | null
  created_at?: string | null
  updated_at?: string | null
  approvals?: Record<string, ProductApproval>
  [key: string]: unknown
}

export interface ProductDocument {
  project_id: string
  document_key?: string
  doc_key?: string
  title?: string
  content: string
  version?: number
  current_version?: number
  updated_at?: string | null
  updated_by?: string | null
  metadata?: Record<string, unknown>
}

export interface ProductUploadedDocument {
  project_id: string
  upload_id: string
  file_name: string
  mime_type?: string | null
  size?: number | null
  content?: string
  summary?: string | null
  content_type?: string | null
  parse_status?: string | null
  parse_error?: string | null
  uploaded_by?: string | null
  created_at?: string | null
  updated_at?: string | null
}

export interface ProductAgentThread {
  project_id: string
  thread_id: string
  role?: string | null
  title?: string | null
  created_at?: string | null
  updated_at?: string | null
  queuedMessages?: Array<QueuedThreadMessage>
}

export interface ProductFeature {
  project_id: string
  feature_id?: string
  feature_key?: string
  title: string
  status?: string | null
  module?: string | null
  summary?: string | null
  description?: string | null
  depends_on?: Array<string>
  thread_id?: string | null
  engineering_thread_id?: string | null
  pr_url?: string | null
  design_document_key?: string | null
  design_doc_key?: string | null
  updated_at?: string | null
  [key: string]: unknown
}

export interface ProductEngineeringTask {
  project_id: string
  task_id: string
  feature_id?: string
  feature_key?: string
  title?: string
  status?: string | null
  thread_id?: string | null
  run_id?: string | null
  prompt?: string | null
  pr_url?: string | null
  created_at?: string | null
  updated_at?: string | null
  [key: string]: unknown
}

export interface ProductProjectDetail extends ProductProjectSummary {
  project: ProductProjectRecord
  documents: Array<ProductDocument>
  uploadedDocuments: Array<ProductUploadedDocument>
  productThreads: Array<ProductAgentThread>
  features: Array<ProductFeature>
  engineeringTasks: Array<ProductEngineeringTask>
  threadId?: string
  runId?: string | null
}

export interface ProductProjectCreateRequest {
  title: string
  prompt?: string | null
  repo?: string | null
}

export interface ProductProjectMessageRequest {
  content: string
  thread_id?: string | null
}

export interface ProductProjectThreadCreateRequest {
  title?: string | null
}

export interface ProductUploadRequest {
  file_name: string
  content?: string | null
  data_base64?: string | null
  mime_type?: string | null
  size?: number | null
}

export interface ProductApprovalDecisionRequest {
  approved: boolean
  notes?: string | null
  continue_run?: boolean
  thread_id?: string | null
}

const API_BASE = (import.meta.env.VITE_DASHBOARD_API_BASE_URL ?? "").replace(
  /\/$/,
  ""
)

export const agentsLangGraphApiUrl = `${API_BASE}/dashboard/api`

async function agentsRequest<T>(
  path: string,
  init: RequestInit = {}
): Promise<T> {
  const res = await fetch(`${API_BASE}/dashboard/api${path}`, {
    ...init,
    credentials: "include",
    headers: {
      "Content-Type": "application/json",
      ...(init.headers ?? {}),
    },
  })
  if (!res.ok) {
    let message = res.statusText
    try {
      const body = await res.json()
      if (body?.detail) {
        message =
          typeof body.detail === "string"
            ? body.detail
            : JSON.stringify(body.detail)
      }
    } catch {
      /* ignore */
    }
    throw new AgentsApiError(res.status, message)
  }
  if (res.status === 204) return undefined as T
  return (await res.json()) as T
}

function filenameFromContentDisposition(value: string | null): string | null {
  const match = /filename="([^"]+)"/.exec(value ?? "")
  return match?.[1] ?? null
}

async function agentsBlobRequest(path: string): Promise<ThreadRecoveryPatch> {
  const res = await fetch(`${API_BASE}/dashboard/api${path}`, {
    credentials: "include",
    headers: { Accept: "text/x-diff" },
  })
  if (!res.ok) {
    let message = res.statusText
    try {
      const body = await res.json()
      if (body?.detail) {
        message =
          typeof body.detail === "string"
            ? body.detail
            : JSON.stringify(body.detail)
      }
    } catch {
      /* ignore */
    }
    throw new AgentsApiError(res.status, message)
  }
  return {
    blob: await res.blob(),
    filename:
      filenameFromContentDisposition(res.headers.get("content-disposition")) ??
      "open-swe-recovery.patch",
  }
}

function buildThreadsPageQuery(params: ThreadsPageParams): string {
  const search = new URLSearchParams()
  if (params.limit != null) search.set("limit", String(params.limit))
  if (params.offset != null) search.set("offset", String(params.offset))
  if (params.all != null) search.set("all", String(params.all))
  if (params.resolved != null) search.set("resolved", String(params.resolved))
  if (params.viewed != null) search.set("viewed", String(params.viewed))
  if (params.source) search.set("source", params.source)
  if (params.status) search.set("status", params.status)
  if (params.q) search.set("q", params.q)
  const query = search.toString()
  return query ? `?${query}` : ""
}

function buildSidebarThreadsQuery(params: {
  activeLimit?: number
  resolvedLimit?: number
}): string {
  const search = new URLSearchParams()
  if (params.activeLimit != null) {
    search.set("active_limit", String(params.activeLimit))
  }
  if (params.resolvedLimit != null) {
    search.set("resolved_limit", String(params.resolvedLimit))
  }
  const query = search.toString()
  return query ? `?${query}` : ""
}

export const agentsApi = {
  langGraphApiUrl: agentsLangGraphApiUrl,
  listSidebarThreads: (params: {
    activeLimit?: number
    resolvedLimit?: number
  }) =>
    agentsRequest<SidebarThreads>(
      `/threads/sidebar${buildSidebarThreadsQuery(params)}`
    ),
  listThreadsPage: (params: ThreadsPageParams = {}) =>
    agentsRequest<ThreadsPage>(`/threads/page${buildThreadsPageQuery(params)}`),
  resolveThread: (threadId: string, resolved: boolean) =>
    agentsRequest<AgentThread>(
      `/threads/${encodeURIComponent(threadId)}/resolve`,
      {
        method: "POST",
        body: JSON.stringify({ resolved }),
      }
    ),
  listSchedules: () => agentsRequest<Array<AgentSchedule>>("/schedules"),
  createSchedule: (body: ScheduleCreateRequest) =>
    agentsRequest<AgentSchedule>("/schedules", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  updateSchedule: (scheduleId: string, body: ScheduleUpdateRequest) =>
    agentsRequest<AgentSchedule>(
      `/schedules/${encodeURIComponent(scheduleId)}`,
      {
        method: "PATCH",
        body: JSON.stringify(body),
      }
    ),
  deleteSchedule: (scheduleId: string) =>
    agentsRequest<void>(`/schedules/${encodeURIComponent(scheduleId)}`, {
      method: "DELETE",
    }),
  listProductProjects: () =>
    agentsRequest<Array<ProductProjectSummary>>("/product-projects"),
  createProductProject: (body: ProductProjectCreateRequest) =>
    agentsRequest<ProductProjectDetail>("/product-projects", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getProductProject: (projectId: string) =>
    agentsRequest<ProductProjectDetail>(
      `/product-projects/${encodeURIComponent(projectId)}`
    ),
  sendProductProjectMessage: (
    projectId: string,
    body: ProductProjectMessageRequest
  ) =>
    agentsRequest<ProductProjectDetail>(
      `/product-projects/${encodeURIComponent(projectId)}/messages`,
      {
        method: "POST",
        body: JSON.stringify(body),
      }
    ),
  createProductThread: (
    projectId: string,
    body: ProductProjectThreadCreateRequest = {}
  ) =>
    agentsRequest<ProductProjectDetail>(
      `/product-projects/${encodeURIComponent(projectId)}/threads`,
      {
        method: "POST",
        body: JSON.stringify(body),
      }
    ),
  uploadProductDocument: (projectId: string, body: ProductUploadRequest) =>
    agentsRequest<ProductProjectDetail>(
      `/product-projects/${encodeURIComponent(projectId)}/uploads`,
      {
        method: "POST",
        body: JSON.stringify(body),
      }
    ),
  deleteProductUpload: (projectId: string, uploadId: string) =>
    agentsRequest<ProductProjectDetail>(
      `/product-projects/${encodeURIComponent(projectId)}/uploads/${encodeURIComponent(uploadId)}`,
      { method: "DELETE" }
    ),
  deleteProductProject: (projectId: string) =>
    agentsRequest<void>(`/product-projects/${encodeURIComponent(projectId)}`, {
      method: "DELETE",
    }),
  decideProductApproval: (
    projectId: string,
    approvalKey: string,
    body: ProductApprovalDecisionRequest
  ) =>
    agentsRequest<ProductProjectDetail>(
      `/product-projects/${encodeURIComponent(projectId)}/approvals/${encodeURIComponent(approvalKey)}`,
      {
        method: "POST",
        body: JSON.stringify(body),
      }
    ),
  getThread: (threadId: string, options?: { markViewed?: boolean }) =>
    agentsRequest<AgentThread>(
      `/threads/${encodeURIComponent(threadId)}${
        options?.markViewed === false ? "?mark_viewed=false" : ""
      }`
    ),
  listWorkflowApprovals: (threadId: string) =>
    agentsRequest<WorkflowPushApprovalsResponse>(
      `/workflow-approval/${encodeURIComponent(threadId)}`
    ),
  approveWorkflowPush: (threadId: string, fingerprint: string) =>
    agentsRequest<{ status: string; fingerprint: string }>(
      `/workflow-approval/${encodeURIComponent(threadId)}/${encodeURIComponent(fingerprint)}/approve`,
      { method: "POST" }
    ),
  rejectWorkflowPush: (threadId: string, fingerprint: string) =>
    agentsRequest<{ status: string; fingerprint: string }>(
      `/workflow-approval/${encodeURIComponent(threadId)}/${encodeURIComponent(fingerprint)}/reject`,
      { method: "POST" }
    ),
  queueMessage: (threadId: string, body: ThreadMessageRequest) =>
    agentsRequest<AgentThread>(
      `/threads/${encodeURIComponent(threadId)}/messages`,
      {
        method: "POST",
        body: JSON.stringify(body),
      }
    ),
  cancelThread: (threadId: string) =>
    agentsRequest<AgentThread>(
      `/threads/${encodeURIComponent(threadId)}/cancel`,
      {
        method: "POST",
      }
    ),
  adminCancelThread: (threadId: string) =>
    agentsRequest<AgentThread>(
      `/admin/threads/${encodeURIComponent(threadId)}/cancel`,
      {
        method: "POST",
      }
    ),
  deleteThread: (threadId: string) =>
    agentsRequest<void>(`/threads/${encodeURIComponent(threadId)}`, {
      method: "DELETE",
    }),
  getThreadPrDiff: (threadId: string) =>
    agentsRequest<ThreadPrDiff>(
      `/threads/${encodeURIComponent(threadId)}/pr-diff`
    ),
  downloadThreadRecoveryPatch: (threadId: string) =>
    agentsBlobRequest(
      `/threads/${encodeURIComponent(threadId)}/recovery.patch`
    ),
  streamUrl: (threadId: string) =>
    `${API_BASE}/dashboard/api/threads/${encodeURIComponent(threadId)}/stream`,
}

export type ThreadGroup = "today" | "last7" | "last30" | "older"

export function groupThreads(
  threads: Array<AgentThread>
): Record<ThreadGroup, Array<AgentThread>> {
  const todayStart = new Date()
  todayStart.setHours(0, 0, 0, 0)
  const sevenDaysAgo = Date.now() - 7 * 24 * 60 * 60 * 1000
  const thirtyDaysAgo = Date.now() - 30 * 24 * 60 * 60 * 1000

  const groups: Record<ThreadGroup, Array<AgentThread>> = {
    today: [],
    last7: [],
    last30: [],
    older: [],
  }

  for (const thread of [...threads].sort((a, b) => b.updatedAt - a.updatedAt)) {
    if (thread.updatedAt >= todayStart.getTime()) {
      groups.today.push(thread)
    } else if (thread.updatedAt >= sevenDaysAgo) {
      groups.last7.push(thread)
    } else if (thread.updatedAt >= thirtyDaysAgo) {
      groups.last30.push(thread)
    } else {
      groups.older.push(thread)
    }
  }

  return groups
}
