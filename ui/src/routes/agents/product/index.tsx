import { createFileRoute } from "@tanstack/react-router"

import { ProductProjectsPage } from "@/features/agents/components/ProductProjectsPage"

export const Route = createFileRoute("/agents/product/")({
  component: ProductProjectsRoute,
})

function ProductProjectsRoute() {
  return <ProductProjectsPage />
}
