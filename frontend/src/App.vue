<script setup lang="ts">
import { computed, onUnmounted, ref, watchEffect } from "vue";
import { browserLocale, messages, type Locale } from "./i18n";

type RetrievalMethod = "lexical" | "hybrid";

interface Source {
  id: number;
  title: string;
  url: string;
  start_char: number;
  end_char: number;
  text: string;
}

interface ChatResponse {
  experimental: true;
  status: "generated" | "ungrounded" | "sources" | "refused";
  retrieval_status: string;
  retrieval_method: RetrievalMethod;
  answer: string;
  sources: Source[];
  model: string | null;
  corpus_sha256: string;
}

const question = ref("");
const loading = ref(false);
const locale = ref<Locale>(browserLocale(navigator.language));
const text = computed(() => messages[locale.value]);
const error = ref<
  | { kind: "http"; status: number }
  | { kind: "invalidResponse" | "invalidJson" | "networkError" | "unknownError"; message?: string }
  | null
>(null);
const result = ref<ChatResponse | null>(null);
const submittedQuestion = ref("");
const elapsedMs = ref<number | null>(null);
const warmSeconds = ref<number | null>(null);
let requestTimer: ReturnType<typeof setInterval> | undefined;
let warmTimer: ReturnType<typeof setInterval> | undefined;
let warmDeadline = 0;
const warmWindowSeconds = 60;

watchEffect(() => {
  document.documentElement.lang = locale.value;
  document.title = locale.value === "uk"
    ? "Кобзар AI — розмова про твори Тараса Шевченка"
    : "Kobzar AI — a conversation about Taras Shevchenko's works";
});

const errorMessage = computed(() => {
  if (!error.value) return "";
  if (error.value.kind !== "http")
    return error.value.message ?? text.value[error.value.kind];
  const details: Record<number, string> = {
    422: text.value.error422,
    429: text.value.error429,
    502: text.value.error502,
    504: text.value.error504,
  };
  return `${text.value.serverError} (${error.value.status}). ${details[error.value.status] ?? text.value.errorRetry}`;
});

const canSubmit = computed(
  () => question.value.trim().length > 0 && !loading.value,
);
const responseHeading = computed(() => {
  if (result.value?.retrieval_status === "term_not_found")
    return text.value.noMatches;
  if (result.value?.status === "sources") return text.value.foundFragments;
  if (result.value?.status === "refused") return text.value.clarification;
  if (result.value?.status === "ungrounded") return text.value.ungroundedHeading;
  return text.value.answer;
});

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isSource(value: unknown): value is Source {
  return (
    isRecord(value) &&
    typeof value.id === "number" &&
    typeof value.title === "string" &&
    typeof value.url === "string" &&
    typeof value.start_char === "number" &&
    typeof value.end_char === "number" &&
    typeof value.text === "string"
  );
}

function isChatResponse(value: unknown): value is ChatResponse {
  return (
    isRecord(value) &&
    value.experimental === true &&
    (value.status === "generated" ||
      value.status === "ungrounded" ||
      value.status === "sources" ||
      value.status === "refused") &&
    typeof value.retrieval_status === "string" &&
    (value.retrieval_method === "lexical" ||
      value.retrieval_method === "hybrid") &&
    typeof value.answer === "string" &&
    Array.isArray(value.sources) &&
    value.sources.every(isSource) &&
    (value.model === null || typeof value.model === "string") &&
    typeof value.corpus_sha256 === "string"
  );
}

function sourceUrl(url: string): string | undefined {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:"
      ? parsed.href
      : undefined;
  } catch {
    return undefined;
  }
}

function stopRequestTimer() {
  if (requestTimer !== undefined) {
    clearInterval(requestTimer);
    requestTimer = undefined;
  }
}

function formatElapsedTime(milliseconds: number | null): string {
  return `${((milliseconds ?? 0) / 1000).toFixed(1)} ${text.value.seconds}`;
}

function updateWarmCountdown() {
  warmSeconds.value = Math.max(0, Math.ceil((warmDeadline - performance.now()) / 1000));
  if (warmSeconds.value === 0 && warmTimer !== undefined) {
    clearInterval(warmTimer);
    warmTimer = undefined;
  }
}

function startWarmCountdown() {
  if (warmTimer !== undefined) clearInterval(warmTimer);
  warmDeadline = performance.now() + warmWindowSeconds * 1000;
  updateWarmCountdown();
  warmTimer = setInterval(updateWarmCountdown, 1000);
}

onUnmounted(() => {
  stopRequestTimer();
  if (warmTimer !== undefined) clearInterval(warmTimer);
});

function handleQuestionKeydown(event: KeyboardEvent) {
  if (
    event.key !== "Enter" ||
    event.shiftKey ||
    event.ctrlKey ||
    event.altKey ||
    event.metaKey ||
    event.isComposing ||
    event.keyCode === 229
  ) return;

  event.preventDefault();
  if (!event.repeat) void submitQuestion();
}

async function submitQuestion() {
  if (!canSubmit.value) return;

  stopRequestTimer();
  const startedAt = performance.now();
  elapsedMs.value = 0;
  requestTimer = setInterval(() => {
    elapsedMs.value = performance.now() - startedAt;
  }, 100);

  const prompt = question.value.trim();
  loading.value = true;
  error.value = null;
  result.value = null;
  submittedQuestion.value = prompt;

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: prompt,
        mode: "auto",
        retrieval_method: "hybrid",
        answer_mode: "generated",
        allow_ungrounded: true,
      }),
    });
    if (!response.ok) {
      error.value = { kind: "http", status: response.status };
      return;
    }
    const data: unknown = await response.json();
    if (!isChatResponse(data)) {
      error.value = { kind: "invalidResponse" };
      return;
    }
    result.value = data;
    if (data.status === "generated" || data.status === "ungrounded") {
      startWarmCountdown();
    }
  } catch (caught) {
    if (caught instanceof SyntaxError) {
      error.value = { kind: "invalidJson" };
    } else if (caught instanceof TypeError) {
      error.value = { kind: "networkError" };
    } else {
      error.value = {
        kind: "unknownError",
        message: caught instanceof Error ? caught.message : undefined,
      };
    }
  } finally {
    stopRequestTimer();
    elapsedMs.value = performance.now() - startedAt;
    loading.value = false;
  }
}
</script>

<template>
  <div class="page">
    <header class="masthead">
      <a class="brand" href="#top" :aria-label="text.brandLabel">
        <span class="brand-mark" aria-hidden="true">✣</span>
        <span>{{ text.brand }}<span class="brand-accent"> AI</span></span>
      </a>
      <div class="masthead-note">
        <span class="status-dot"></span> {{ text.projectNote }}
      </div>
      <div class="header-actions">
        <a class="header-link" href="#about">{{ text.aboutLink }} <span aria-hidden="true">↗</span></a>
        <select v-model="locale" class="language-switcher" :aria-label="text.language">
          <option value="uk" lang="uk">Українська</option>
          <option value="en" lang="en">English</option>
        </select>
      </div>
    </header>

    <main id="top" class="main">
      <div class="ornament-rule" aria-hidden="true"><span>✦</span></div>
      <section class="hero" aria-labelledby="page-title">
        <div class="hero-copy">
          <div class="eyebrow">
            <span class="eyebrow-line"></span> {{ text.eyebrow }}
          </div>
          <h1 id="page-title">{{ text.heroTitle }}<br /><em>{{ text.heroTitleAccent }}</em></h1>
          <p class="hero-description">{{ text.heroDescription }}</p>
          <div class="hero-signature">
            <span aria-hidden="true">✳</span> {{ text.signature }}
          </div>
        </div>
        <figure class="portrait">
          <div class="portrait-frame">
            <img
              src="/shevchenko-portrait-1858.jpg"
              :alt="text.portraitAlt"
            />
          </div>
          <figcaption>{{ text.portraitCaption }} <span>·</span> 1858</figcaption>
        </figure>
        <div class="hero-aside" aria-hidden="true">
          <span>{{ text.asideSource }}</span><i></i><span>{{ text.asideRespect }}</span>
        </div>
      </section>

      <section class="workspace" aria-labelledby="workspace-title">
        <div class="section-heading">
          <div>
            <div class="eyebrow">
              <span class="red-diamond">◆</span> {{ text.questionEyebrow }}
            </div>
            <h2 id="workspace-title">{{ text.workspaceTitle }}</h2>
          </div>
          <div class="section-number" aria-hidden="true">
            01 <span>/</span> 02
          </div>
        </div>

        <div class="notice">
          <span class="notice-icon" aria-hidden="true">✳</span>
          <p>{{ text.notice }}</p>
        </div>

        <form class="question-form" @submit.prevent="submitQuestion">
          <label class="input-label" for="question"
            >{{ text.questionLabel }} <span>✦</span></label
          >
          <div class="input-wrap">
            <textarea
              id="question"
              v-model="question"
              :disabled="loading"
              maxlength="4000"
              rows="3"
              :placeholder="text.placeholder"
              aria-describedby="input-hint"
              @keydown="handleQuestionKeydown"
            ></textarea>
            <div class="input-bottom">
              <span id="input-hint"
                >{{ text.inputHint }}</span
              >
              <span>{{ question.length }} / 4000</span>
            </div>
          </div>

          <div class="examples">
            <span>{{ text.examplesLabel }}</span>
            <button
              v-for="example in text.examples"
              :key="example"
              type="button"
              lang="uk"
              :disabled="loading"
              @click="question = example"
            >
              {{ example }} <span aria-hidden="true">↗</span>
            </button>
          </div>

          <p class="startup-notice">{{ text.startupNotice }}</p>

          <div v-if="warmSeconds !== null" class="warm-countdown">
            <div class="warm-countdown-heading">
              <span>{{ text.warmHeading }}</span>
              <strong>{{ warmSeconds }} {{ text.seconds }}</strong>
            </div>
            <progress
              :value="warmSeconds"
              :max="warmWindowSeconds"
              :aria-label="text.warmHeading"
            ></progress>
            <p>
              {{ text.warmDescription }}
              <span v-if="warmSeconds === 0">{{ text.warmExpired }}</span>
            </p>
          </div>

          <div class="form-footer">
            <span class="footer-hint"
              ><span aria-hidden="true">✧</span> {{ text.footerHint }}</span
            >
            <button class="submit-button" type="submit" :disabled="!canSubmit">
              {{ loading ? text.submitting : text.submit }}
              <span aria-hidden="true">{{ loading ? "···" : "↗" }}</span>
            </button>
          </div>
        </form>

        <div
          v-if="loading || elapsedMs !== null"
          class="feedback feedback-timing"
        >
          <span v-if="loading" role="status">
            {{ text.loading }}
          </span>
          <span v-else>{{ text.completed }}</span>
          <strong class="request-timer" aria-live="off">
            {{ loading ? text.elapsed : text.requestTime }}:
            {{ formatElapsedTime(elapsedMs) }}
          </strong>
        </div>
        <div v-if="error" class="feedback feedback-error" role="alert">
          <strong>{{ text.errorHeading }}</strong> {{ errorMessage }}
          {{ text.errorHint }}
        </div>

        <section
          v-if="result"
          class="result"
          aria-live="polite"
          aria-labelledby="result-title"
        >
          <div class="result-heading">
            <div>
              <div class="eyebrow">
                <span class="red-diamond">◆</span> {{ text.resultLabel }}
              </div>
              <h2 id="result-title">{{ responseHeading }}</h2>
            </div>
            <span class="section-number" aria-hidden="true"
              >02 <span>/</span> 02</span
            >
          </div>
          <p class="result-question">{{ submittedQuestion }}</p>
          <p class="result-answer" lang="uk">{{ result.answer }}</p>
          <p v-if="result.status === 'generated'" class="result-warning">
            {{ text.generatedWarning }}
          </p>
          <p v-if="result.status === 'ungrounded'" class="result-warning">
            {{ text.ungroundedWarning }}
          </p>
          <p v-if="result.sources.length" class="sources-heading">
            {{ text.sourcesLabel }}
            <span>{{ String(result.sources.length).padStart(2, "0") }}</span>
          </p>
          <details
            v-for="(source, index) in result.sources"
            :key="`${source.id}-${source.start_char}-${source.end_char}`"
            class="source"
            open
          >
            <summary>
              <span
                ><span class="source-number">{{
                  String(index + 1).padStart(2, "0")
                }}</span>
                <span lang="uk">{{ source.title }}</span></span
              ><span class="settings-plus" aria-hidden="true">+</span>
            </summary>
            <div class="source-content">
              <p lang="uk">{{ source.text }}</p>
              <a
                v-if="sourceUrl(source.url)"
                :href="sourceUrl(source.url)"
                target="_blank"
                rel="noopener noreferrer"
                >{{ text.openSource }}</a
              >
              <span v-else class="source-link-error"
                >{{ text.sourceUnavailable }}</span
              >
            </div>
          </details>
        </section>
      </section>

      <section id="about" class="about-rag" aria-labelledby="about-title">
        <div class="eyebrow">
          <span class="red-diamond">◆</span> {{ text.aboutLabel }}
        </div>
        <h2 id="about-title">{{ text.aboutTitle }}</h2>
        <p>{{ text.aboutIntro }}</p>
        <ol>
          <li>{{ text.aboutStep1 }}</li>
          <li>{{ text.aboutStep2 }}</li>
          <li>{{ text.aboutStep3 }}</li>
        </ol>
        <p>{{ text.aboutOutro }}</p>
      </section>
    </main>

    <footer class="site-footer">
      <div>
        <strong>{{ text.brand }}<span> AI</span></strong>
        <p>{{ text.footerTagline }}</p>
      </div>
      <div class="footer-credit">
        {{ text.photoCredit }} ·
        <a
          href="https://commons.wikimedia.org/wiki/File:Taras_H._Shevchenko.jpg"
          target="_blank"
          rel="noopener noreferrer"
          >WIKIMEDIA COMMONS ↗</a
        >
      </div>
      <nav class="footer-socials" :aria-label="text.socialLabel">
        <a
          href="https://maxandreev.dev/"
          target="_blank"
          rel="noopener noreferrer"
          :aria-label="text.portfolioLabel"
          :title="text.portfolioTitle"
        >
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <circle cx="12" cy="12" r="9" />
            <path d="M3.5 12h17M12 3c2.4 2.4 3.5 5.4 3.5 9S14.4 18.6 12 21c-2.4-2.4-3.5-5.4-3.5-9S9.6 5.4 12 3Z" />
          </svg>
        </a>
        <a
          href="https://www.linkedin.com/in/max-andreev-dev/"
          target="_blank"
          rel="noopener noreferrer"
          :aria-label="text.linkedinLabel"
          title="LinkedIn"
        >
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path
              d="M19 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V5a2 2 0 0 0-2-2ZM8.34 18H5.67V9.4h2.67V18ZM7 8.23a1.55 1.55 0 1 1 .02-3.1A1.55 1.55 0 0 1 7 8.23ZM18.34 18h-2.67v-4.18c0-1-.02-2.28-1.39-2.28-1.39 0-1.6 1.08-1.6 2.2V18h-2.67V9.4h2.56v1.18h.04a2.81 2.81 0 0 1 2.53-1.39c2.7 0 3.2 1.78 3.2 4.1V18Z"
            />
          </svg>
        </a>
        <a
          href="https://github.com/MaxAndreev27/kobzarai"
          target="_blank"
          rel="noopener noreferrer"
          :aria-label="text.githubLabel"
          title="GitHub"
        >
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path
              d="M12 .9a11.1 11.1 0 0 0-3.51 21.63c.56.1.76-.24.76-.54v-2.1c-3.1.68-3.76-1.32-3.76-1.32-.5-1.29-1.23-1.63-1.23-1.63-1.01-.7.08-.69.08-.69 1.12.08 1.71 1.15 1.71 1.15.99 1.7 2.6 1.21 3.23.93.1-.72.39-1.21.7-1.49-2.47-.28-5.07-1.24-5.07-5.5 0-1.22.44-2.22 1.15-3-.12-.28-.5-1.42.11-2.96 0 0 .94-.3 3.05 1.15a10.6 10.6 0 0 1 5.55 0c2.11-1.45 3.05-1.15 3.05-1.15.61 1.54.23 2.68.11 2.96.72.78 1.15 1.78 1.15 3 0 4.27-2.61 5.21-5.09 5.49.4.35.76 1.02.76 2.06v3.05c0 .3.2.65.77.54A11.1 11.1 0 0 0 12 .9Z"
            />
          </svg>
        </a>
      </nav>
      <div class="footer-ornament" aria-hidden="true">✣ &nbsp; ✣ &nbsp; ✣</div>
    </footer>
  </div>
</template>
