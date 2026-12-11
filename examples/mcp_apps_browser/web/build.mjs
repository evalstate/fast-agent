import { build } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

for (const input of ["host.html", "sandbox.html", "app.html"]) {
  await build({
    configFile: false,
    plugins: [viteSingleFile()],
    build: {
      emptyOutDir: input === "host.html",
      rollupOptions: { input },
    },
  });
}
