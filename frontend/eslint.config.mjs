import { defineConfig, globalIgnores } from "eslint/config";
import nextVitals from "eslint-config-next/core-web-vitals";
import nextTs from "eslint-config-next/typescript";

const eslintConfig = defineConfig([
  ...nextVitals,
  ...nextTs,
  {
    rules: {
      // The views load their data from our API in an effect on mount and set
      // state when the response arrives. The rule also flags the loading
      // flags those effects reset, which is intentional here; there is no
      // data-fetching library in this project to move them into.
      "react-hooks/set-state-in-effect": "off",
      // Hard navigations are used on purpose for downloads (file responses)
      // and for the post-logout / session-expiry redirect, which must drop all
      // client state.
      "@next/next/no-location-assign-relative-destination": "off",
    },
  },
  globalIgnores([".next/**", "out/**", "build/**", "next-env.d.ts"]),
]);

export default eslintConfig;
