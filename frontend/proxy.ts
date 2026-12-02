import { NextResponse, type NextRequest } from "next/server";

// Optimistic redirects only: this checks that a session cookie exists, not that
// it is valid (Proxy must stay cheap). Every page and API route verifies the
// session against the database itself -- see lib/session.ts.

const SESSION_COOKIE = "snaprag_session";
const APP_PREFIXES = ["/chat", "/library", "/history", "/memory", "/settings", "/usage"];
const AUTH_PAGES = ["/login", "/signup", "/forgot-password"];

export function proxy(request: NextRequest) {
  const { pathname } = request.nextUrl;
  const hasSession = request.cookies.has(SESSION_COOKIE);

  if (!hasSession && APP_PREFIXES.some((p) => pathname === p || pathname.startsWith(p + "/"))) {
    const url = new URL("/login", request.url);
    url.searchParams.set("next", pathname);
    return NextResponse.redirect(url);
  }

  if (hasSession && AUTH_PAGES.includes(pathname)) {
    return NextResponse.redirect(new URL("/chat", request.url));
  }

  return NextResponse.next();
}

// API routes are excluded: they answer 401 themselves, and Proxy would
// otherwise buffer large upload bodies.
export const config = {
  matcher: ["/((?!api|_next/static|_next/image|favicon.ico|.*\.(?:svg|png|jpg|jpeg|gif|webp|ico|pdf)$).*)"],
};
