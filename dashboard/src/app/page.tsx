"use client";

import dynamic from "next/dynamic";

// Force entire dashboard to client-only — no SSR needed for a local benchmark tool
const ClientPage = dynamic(() => import("./ClientPage"), { ssr: false });

export default function Page() {
  return <ClientPage />;
}
