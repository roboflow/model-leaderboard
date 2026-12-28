import { mkdirSync, writeFileSync } from 'node:fs';

// GitHub Pages serves docs directly. Keep explicit targets for non-JS
// clients and use replace() to carry campaign parameters and fragments.
const routes = {
  'index.html': '/evals',
  'pcs/index.html': '/leaderboards/pcs',
  'methodology/index.html': '/leaderboards/methodology',
  'faq/index.html': '/leaderboards/faq',
  '404.html': '/evals',
  '404/index.html': '/evals',
  '_not-found/index.html': '/evals',
};

for (const [file, path] of Object.entries(routes)) {
  const url = 'https://playground.roboflow.com' + path;
  const output = new URL('../docs/' + file, import.meta.url);
  mkdirSync(new URL('.', output), { recursive: true });
  writeFileSync(output, `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Roboflow Playground</title>
  <link rel="canonical" href="${url}">
  <script>location.replace("${url}" + location.search + location.hash)</script>
  <meta http-equiv="refresh" content="0;url=${url}">
</head>
<body><a href="${url}">Continue to Roboflow Playground</a></body>
</html>
`);
}
