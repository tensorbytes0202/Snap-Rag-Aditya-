import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // The TiDB CA file (../cert) is read by Prisma from the path in
  // DATABASE_URL during local development only; deployments use
  // `sslaccept=strict` with the system CAs, so nothing outside frontend/ is
  // bundled and output tracing stays rooted here.
  // The app is also opened from this LAN address during development. Next
  // blocks dev assets from non-localhost origins unless they are allowlisted.
  allowedDevOrigins: ["192.168.56.1"],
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
