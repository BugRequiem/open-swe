import { createFileRoute } from "@tanstack/react-router"

import { ProductProjectDetailPage } from "@/features/agents/components/ProductProjectsPage"

export const Route = createFileRoute("/agents/product/$projectId")({
  component: ProductProjectRoute,
})

function ProductProjectRoute() {
  const { projectId } = Route.useParams()
  return <ProductProjectDetailPage projectId={projectId} />
}
