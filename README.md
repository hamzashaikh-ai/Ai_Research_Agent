# UI Redesign — Support Console

## What's here
Overwrites your entire `frontend/` (except `package.json`, `next.config.js`,
`postcss.config.js`, `.env.local` — no new dependencies needed,
`lucide-react` was already in your `package.json` from before).

```
frontend/tailwind.config.js    # UPDATED: signal color system, custom fonts, animations
frontend/app/globals.css       # UPDATED: CSS vars, signal-grid background, focus styles
frontend/app/layout.tsx        # UPDATED: Space Grotesk / IBM Plex Sans / IBM Plex Mono
frontend/app/page.tsx          # UPDATED: loading state matches new design
frontend/app/login/page.tsx    # UPDATED: restyled to match
frontend/app/register/page.tsx # UPDATED: restyled to match
frontend/app/chat/page.tsx     # UPDATED: full console redesign (see below)
frontend/lib/agentTheme.ts     # NEW: the color/label system every agent uses
frontend/lib/types.ts          # UPDATED: added `agents` array to ChatMessage
```

## Setup
```bash
cd frontend
npm install   # lucide-react wasn't installed yet if you haven't run this since Phase 2
npm run dev
```

## The design concept: a diagnostics console, not a generic chatbot

Since this whole project is fundamentally a **multi-agent routing
system**, the UI's job is to make that routing visible instead of
hiding it behind identical-looking chat bubbles. The metaphor: an
electronics technician's diagnostic console (fitting, since TechMart
sells electronics) — every agent gets a fixed "signal" color, like
wire-color coding on a circuit diagram:

| Agent | Color |
|---|---|
| Billing | teal `#00C2A8` |
| Technical | blue `#3E7CFF` |
| Product | amber `#F5A623` |
| FAQ | slate `#6B7A90` |
| Complaint | coral `#FF6B4A` |
| General | grey `#B5BDC6` |

### The signature element: the live channel legend
Under the header, there's now a persistent row of all 6 channels. When
a reply comes back, the channel(s) that answered **light up with a
glow** for a couple seconds, then settle into a dimmer "used this
session" state. For a single-agent reply, one channel lights up. For
the multi-agent case (`"paid yesterday but still locked out"`), you'll
see **two channels light up at the same time** — this is the moment
that actually shows the parallel LangGraph routing happening, not just
tells you about it in text.

### Fixing the multi-agent message display
The previous version collapsed a multi-agent reply down to just its
*first* agent's color, which hid the exact thing that makes this
project interesting. Now a merged reply shows a **stacked border** (one
colored strip per contributing agent) and **multiple chips**, so
"billing_agent + technical_agent" visibly reads as two channels, not one.

### Typography
- **Space Grotesk** (display) — headers, has a slightly technical/geometric
  character without being a cliché "AI serif"
  - **IBM Plex Sans** (body) — clean, legible, feels closer to real
  product/device documentation than a generic chat font
- **IBM Plex Mono** (data) — agent labels, source tags, timestamps —
  reinforces the "instrument readout" feel

### Background
Cool light grey (`#F3F5F7`), not the cream/terracotta combination that's
become an AI-generated-design cliché. A very faint dot-grid
(`.signal-grid`, opacity 0.05) appears on the auth pages and empty chat
state only — evokes a schematic/PCB without being loud or literal.

## What I verified before handing this to you
Couldn't run a real build end-to-end in my sandbox — `next/font/google`
needs to fetch from `fonts.googleapis.com` at build time, which this
sandbox can't reach (same class of restriction as huggingface.co and
api.groq.com earlier). So I temporarily swapped in system fonts,
confirmed the actual component code compiles cleanly with zero
TypeScript errors across all 5 routes, then restored the real Google
Fonts imports before packaging this for you. The build will work
normally on your machine since it has real internet access.

## What to actually check once it's running
1. Send a single-topic message (e.g. "how do I get a refund") — confirm
   one channel lights up in the legend and the message has a single
   colored border strip
2. Send the multi-intent test (`"I paid yesterday but the app still
   says I'm locked out"`) — confirm **two** channels light up together,
   and the message shows a stacked two-color border with two chips
3. Check the empty chat state (fresh session, no messages) — the
   quick-prompt buttons and dot-grid background
4. Check `/login` and `/register` for visual consistency with `/chat`
