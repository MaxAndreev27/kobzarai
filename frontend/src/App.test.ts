import { flushPromises, mount } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App.vue'
import { browserLocale } from './i18n'

const response = {
  experimental: true,
  status: 'generated',
  retrieval_status: 'matched',
  retrieval_method: 'hybrid',
  answer: 'Перевірте фрагменти.',
  sources: [{
    id: 1,
    title: 'Твір',
    url: 'https://example.org/work',
    start_char: 0,
    end_char: 14,
    text: 'Текст джерела.',
  }],
  model: null,
  corpus_sha256: 'hash',
}

beforeEach(() => {
  vi.spyOn(navigator, 'language', 'get').mockReturnValue('uk-UA')
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('interface language', () => {
  it('detects Ukrainian variants and falls back to English for other languages', () => {
    expect(browserLocale('uk')).toBe('uk')
    expect(browserLocale('UK-ua')).toBe('uk')
    expect(browserLocale('en-US')).toBe('en')
    expect(browserLocale('fr-FR')).toBe('en')
    expect(browserLocale('')).toBe('en')
    expect(browserLocale('ukrainian')).toBe('en')
  })

  it('starts in the browser language and switches the interface without changing the question', async () => {
    vi.spyOn(navigator, 'language', 'get').mockReturnValue('en-US')
    const wrapper = mount(App)
    expect(wrapper.get('#workspace-title').text()).toBe('What shall we talk about?')
    expect(document.documentElement.lang).toBe('en')
    expect(wrapper.get('textarea').attributes('placeholder')).toContain('For example')
    await wrapper.get('textarea').setValue('Моє запитання')
    await wrapper.get('.language-switcher').setValue('uk')
    expect(wrapper.get('#workspace-title').text()).toBe('Про що поговоримо?')
    expect(document.documentElement.lang).toBe('uk')
    expect(document.title).toContain('Кобзар')
    expect((wrapper.get('textarea').element as HTMLTextAreaElement).value).toBe('Моє запитання')
    wrapper.unmount()
  })

  it('translates an existing error and result while preserving server content', async () => {
    vi.stubGlobal('fetch', vi.fn()
      .mockResolvedValueOnce({ ok: false, status: 429 })
      .mockResolvedValueOnce({ ok: true, json: async () => response }))
    const wrapper = mount(App)
    await wrapper.get('textarea').setValue('Питання')
    await wrapper.get('form').trigger('submit')
    await flushPromises()
    await wrapper.get('.language-switcher').setValue('en')
    expect(wrapper.get('[role="alert"]').text()).toContain('Too many requests')
    expect(wrapper.get('.request-timer').text()).toContain('Request time')

    await wrapper.get('form').trigger('submit')
    await flushPromises()
    expect(wrapper.get('#result-title').text()).toBe('Answer')
    expect(wrapper.get('.result-answer').text()).toBe(response.answer)
    expect(wrapper.get('.source-content p').text()).toBe(response.sources[0].text)
    expect(wrapper.get('.result-answer').attributes('lang')).toBe('uk')
    await wrapper.get('.language-switcher').setValue('uk')
    expect(wrapper.get('#result-title').text()).toBe('Відповідь')
    expect(wrapper.get('.result-warning').text()).toContain('може містити помилки')
    wrapper.unmount()
  })
})

describe('chat form', () => {
  it('renders accessible author and project links that open safely in a new tab', () => {
    const wrapper = mount(App)
    const links = wrapper.findAll('.footer-socials a')

    expect(links).toHaveLength(3)
    expect(links.map((link) => link.attributes('href'))).toEqual([
      'https://maxandreev.dev/',
      'https://www.linkedin.com/in/max-andreev-dev/',
      'https://github.com/MaxAndreev27/kobzarai',
    ])
    for (const link of links) {
      expect(link.attributes('target')).toBe('_blank')
      expect(link.attributes('rel')).toContain('noopener')
      expect(link.attributes('aria-label')).toContain('новій вкладці')
      expect(link.find('svg').exists()).toBe(true)
    }
  })

  it('uses automatic hybrid search and displays the returned passage expanded', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => response })
    vi.stubGlobal('fetch', fetchMock)
    const wrapper = mount(App)

    await wrapper.get('textarea').setValue('Питання про твір')
    await wrapper.get('form').trigger('submit')
    await flushPromises()

    expect(fetchMock).toHaveBeenCalledWith('/api/chat', expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({
        question: 'Питання про твір',
        mode: 'auto',
        retrieval_method: 'hybrid',
        answer_mode: 'generated',
        allow_ungrounded: true,
      }),
    }))
    expect(wrapper.get('.result-answer').text()).toBe('Перевірте фрагменти.')
    expect(wrapper.get('.source-content').text()).toContain('Текст джерела.')
    expect(wrapper.get('.source-content a').attributes('href')).toBe('https://example.org/work')
    expect(wrapper.get('.source').attributes('open')).toBeDefined()
    expect(wrapper.get('.result-warning').text()).toContain('не обов’язково містять відповідь')
    expect(wrapper.find('form select').exists()).toBe(false)
  })

  it('submits with Enter but not with Shift+Enter or while composing text', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => response })
    vi.stubGlobal('fetch', fetchMock)
    const wrapper = mount(App)
    const textarea = wrapper.get('textarea')

    await textarea.trigger('keydown', { key: 'Enter' })
    expect(fetchMock).not.toHaveBeenCalled()

    await textarea.setValue('Питання')
    await textarea.trigger('keydown', { key: 'Enter', shiftKey: true })
    await textarea.trigger('keydown', { key: 'Enter', isComposing: true })
    await textarea.trigger('keydown', { key: 'Enter', keyCode: 229 })
    await textarea.trigger('keydown', { key: 'Enter', repeat: true })
    expect(fetchMock).not.toHaveBeenCalled()

    await textarea.trigger('keydown', { key: 'Enter' })
    await flushPromises()
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(JSON.parse(fetchMock.mock.calls[0][1].body).question).toBe('Питання')
    wrapper.unmount()
  })

  it('updates the request timer, stops it on response, and resets it for the next request', async () => {
    vi.useFakeTimers()
    const pendingResponses: Array<(value: {
      ok: boolean
      json: () => Promise<typeof response>
    }) => void> = []
    const fetchMock = vi.fn(() => new Promise<{
      ok: boolean
      json: () => Promise<typeof response>
    }>((resolve) => pendingResponses.push(resolve)))
    vi.stubGlobal('fetch', fetchMock)
    const wrapper = mount(App)

    expect(wrapper.get('.startup-notice').text()).toContain('Після простою перший запит')
    expect(wrapper.get('.startup-notice').text()).toContain('приблизно 2,5 хвилини')
    await wrapper.get('textarea').setValue('Перше питання')
    await wrapper.get('form').trigger('submit')
    expect(wrapper.get('.startup-notice').text()).toContain('Після прогріву')
    await vi.advanceTimersByTimeAsync(1300)
    expect(wrapper.get('.request-timer').text()).toContain('1.3 с')

    pendingResponses[0]({ ok: true, json: async () => response })
    await Promise.resolve()
    await Promise.resolve()
    await wrapper.vm.$nextTick()
    const firstElapsed = wrapper.get('.request-timer').text()
    expect(firstElapsed).toContain('Час запиту')

    await vi.advanceTimersByTimeAsync(500)
    expect(wrapper.get('.request-timer').text()).toBe(firstElapsed)

    await wrapper.get('textarea').setValue('Друге питання')
    await wrapper.get('form').trigger('submit')
    expect(wrapper.get('.request-timer').text()).toContain('0.0 с')
    await vi.advanceTimersByTimeAsync(700)
    expect(wrapper.get('.request-timer').text()).toContain('0.7 с')

    pendingResponses[1]({ ok: true, json: async () => response })
    await Promise.resolve()
    await Promise.resolve()
    await wrapper.vm.$nextTick()
    const secondElapsed = wrapper.get('.request-timer').text()
    await vi.advanceTimersByTimeAsync(500)
    expect(wrapper.get('.request-timer').text()).toBe(secondElapsed)
  })

  it('counts down after generated answers and restarts for the next one', async () => {
    vi.useFakeTimers()
    vi.stubGlobal('fetch', vi.fn()
      .mockResolvedValueOnce({ ok: true, json: async () => ({ ...response, status: 'ungrounded' }) })
      .mockResolvedValueOnce({ ok: true, json: async () => response }))
    const wrapper = mount(App)

    expect(wrapper.find('.warm-countdown').exists()).toBe(false)
    await wrapper.get('textarea').setValue('Питання')
    await wrapper.get('form').trigger('submit')
    await vi.advanceTimersByTimeAsync(0)
    expect(wrapper.get('progress').attributes('value')).toBe('60')

    await vi.advanceTimersByTimeAsync(30000)
    expect(wrapper.get('progress').attributes('value')).toBe('30')

    await wrapper.get('form').trigger('submit')
    await vi.advanceTimersByTimeAsync(0)
    expect(wrapper.get('progress').attributes('value')).toBe('60')

    await vi.advanceTimersByTimeAsync(61000)
    expect(wrapper.get('progress').attributes('value')).toBe('0')
    expect(wrapper.get('.warm-countdown').text()).toContain('може потребувати повторного запуску')
    wrapper.unmount()
  })

  it('does not reset the countdown for source-only responses, refusals or errors', async () => {
    vi.useFakeTimers()
    vi.stubGlobal('fetch', vi.fn()
      .mockResolvedValueOnce({ ok: true, json: async () => response })
      .mockResolvedValueOnce({ ok: true, json: async () => ({ ...response, status: 'sources' }) })
      .mockResolvedValueOnce({ ok: true, json: async () => ({ ...response, status: 'refused' }) })
      .mockResolvedValueOnce({ ok: false, status: 429 }))
    const wrapper = mount(App)
    await wrapper.get('textarea').setValue('Питання')

    for (let i = 0; i < 4; i++) {
      await wrapper.get('form').trigger('submit')
      await vi.advanceTimersByTimeAsync(0)
      expect(wrapper.get('progress').attributes('value')).toBe(String(60 - i * 10))
      await vi.advanceTimersByTimeAsync(10000)
    }
    wrapper.unmount()
  })

  it('clearly identifies an answer not supported by sources', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        ...response,
        status: 'ungrounded',
        retrieval_status: 'not_found',
        answer: 'Загальна відповідь.',
        sources: [],
        model: 'qwen3.5:9b',
      }),
    }))
    const wrapper = mount(App)
    await wrapper.get('textarea').setValue('Як справи?')
    await wrapper.get('form').trigger('submit')
    await flushPromises()

    expect(wrapper.get('#result-title').text()).toBe('Відповідь без джерел')
    expect(wrapper.get('.result-answer').text()).toBe('Загальна відповідь.')
    expect(wrapper.get('.result-warning').text()).toContain('без підтвердження корпусом')
    expect(wrapper.find('.source').exists()).toBe(false)
  })

  it('renders all matching corpus places returned as sources', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        ...response,
        status: 'sources',
        retrieval_status: 'term_matches',
        answer: 'Знайдено два місця.',
        sources: [
          response.sources[0],
          { ...response.sources[0], start_char: 20, end_char: 35, text: 'Другий уривок.' },
        ],
        model: null,
      }),
    }))
    const wrapper = mount(App)
    await wrapper.get('textarea').setValue('Знайди всі місця зі словом')
    await wrapper.get('form').trigger('submit')
    await flushPromises()

    expect(wrapper.findAll('.source')).toHaveLength(2)
    expect(wrapper.findAll('.source[open]')).toHaveLength(2)
    expect(wrapper.get('.result-answer').text()).toBe('Знайдено два місця.')
    expect(wrapper.text()).toContain('Другий уривок.')
  })

  it('shows HTTP and invalid response errors rather than a result', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({ ok: false, status: 502 })
      .mockResolvedValueOnce({ ok: true, json: async () => ({ answer: 'invalid' }) })
    vi.stubGlobal('fetch', fetchMock)
    const wrapper = mount(App)
    await wrapper.get('textarea').setValue('Питання')

    await wrapper.get('form').trigger('submit')
    await flushPromises()
    expect(wrapper.get('[role="alert"]').text()).toContain('502')
    expect(wrapper.get('[role="alert"]').text()).toContain('виконати пошук')
    expect(wrapper.get('[role="alert"]').text()).not.toContain('Ollama')
    expect(wrapper.find('.result').exists()).toBe(false)

    await wrapper.get('form').trigger('submit')
    await flushPromises()
    expect(wrapper.get('[role="alert"]').text()).toContain('невідомого формату')
    expect(wrapper.find('.result').exists()).toBe(false)
  })

  it('explains when generation is rate-limited', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, status: 429 }))
    const wrapper = mount(App)
    await wrapper.get('textarea').setValue('Питання')
    await wrapper.get('form').trigger('submit')
    await flushPromises()

    expect(wrapper.get('[role="alert"]').text()).toContain('Забагато запитів')
    expect(wrapper.find('.result').exists()).toBe(false)
  })
})
