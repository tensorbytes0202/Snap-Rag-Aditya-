import type { NextConfig } from "next";
import path from "node:path";

const nextConfig: NextConfig = {
  outputFileTracingRoot: path.resolve(process.cwd(), ".."),
  outputFileTracingIncludes: {
    "/*": ["../cert/isrgrootx1.pem"],
  },
  // The app is also opened from this LAN address during development. Next
  // blocks dev assets from non-localhost origins unless they are allowlisted.
  allowedDevOrigins: ["192.168.56.1"],
  // Every page here depends on the signed-in user (cookies, database), so the
  // app is rendered per request; Cache Components / partial prefetching, which
  // are for mostly-static pages, stay off.
  turbopack: {
    // Keep Turbopack and output tracing rooted at the repository for the CA file.
    root: path.resolve(process.cwd(), ".."),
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
