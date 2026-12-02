import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Every page here depends on the signed-in user (cookies, database), so the
  // app is rendered per request; Cache Components / partial prefetching, which
  // are for mostly-static pages, stay off.
  turbopack: {
    // Pin the workspace root so a stray lockfile in a parent folder is ignored.
    root: process.cwd(),
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "X-Frame-Options", value: "SAMEORIGIN" },
          { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
          { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=()" },
        ],
      },
    ];
  },
};

export default nextConfig;
