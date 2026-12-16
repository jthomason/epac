/**
 * EPAC Live Monitor — Native Hermes Desktop Plugin
 *
 * Human-readable, zero-JSON live visibility into EPAC runs:
 * 1. Inline live chat card (`::epac{id="<run_id>"}`) right inside the Hermes session
 * 2. Dockable Right Pane ("EPAC") beside any chat
 * 3. Left Sidebar ("EPAC") -> full `/epac` Mission Control page
 * 4. Statusbar Chip (`statusBar.right`) + ⌘K Command Palette entry
 *
 * Plain ESM, loaded uncompiled by Hermes Desktop.
 * Only these imports resolve: @hermes/plugin-sdk, react, react/jsx-runtime.
 */

import {
  atom,
  Badge,
  Button,
  cn,
  EmptyState,
  GlyphSpinner,
  haptic,
  host,
  Input,
  PALETTE_AREA,
  ROUTES_AREA,
  SIDEBAR_NAV_AREA,
  StatusDot,
  Tip,
  TRANSCRIPT_DIRECTIVE_AREA,
  useQuery,
  useQueryClient,
  useValue
} from '@hermes/plugin-sdk'
import { useEffect, useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'

const ID = 'epac'
const RUNS_QUERY_KEY = ['plugin', 'epac', 'runs']
const $focusedRunId = atom('')
const $focusedTab = atom('trace')

function openRunInMonitor(runId, tab = 'live') {
  if (runId) $focusedRunId.set(runId)
  if (tab) $focusedTab.set(tab)
  host.navigate('/epac')
}

function failedStageLabel(run) {
  const fp = (run?.failed_phase || '').toLowerCase()
  if (fp === 'planning') return 'Planner'
  if (fp === 'plan_critique' || fp === 'output_critique') return 'Critic'
  if (fp === 'acting') return 'Actor'
  if (fp.startsWith('expert')) return 'Expert'
  if (run?.error && /actor/i.test(run.error)) return 'Actor'
  if (run?.error && /critic/i.test(run.error)) return 'Critic'
  if (run?.error && /planner/i.test(run.error)) return 'Planner'
  return 'Stage'
}

function formatElapsed(startedAtMs, nowMs) {
  if (!startedAtMs) return ''
  const sec = Math.max(0, Math.floor((nowMs - startedAtMs) / 1000))
  if (sec < 60) return `${sec}s`
  const min = Math.floor(sec / 60)
  return `${min}m ${sec % 60}s`
}

function formatAgo(isoStr, nowMs) {
  if (!isoStr) return ''
  const ts = Date.parse(isoStr)
  if (!Number.isFinite(ts)) return ''
  const sec = Math.max(0, Math.floor((nowMs - ts) / 1000))
  if (sec < 60) return 'just now'
  const min = Math.floor(sec / 60)
  if (min < 60) return `${min}m ago`
  const hr = Math.floor(min / 60)
  if (hr < 24) return `${hr}h ago`
  return `${Math.floor(hr / 24)}d ago`
}

function shortModel(name) {
  if (!name) return '—'
  if (name === 'human') return 'You (Human)'
  const parts = String(name).split('/')
  return parts[parts.length - 1]
}

function statusTone(status) {
  if (status === 'running' || status === 'pending') return 'good'
  if (status === 'ready_for_expert' || status === 'awaiting_human') return 'warn'
  if (status === 'shipped') return 'good'
  if (status === 'failed') return 'bad'
  return 'muted'
}

function humanStatusLabel(status) {
  switch (status) {
    case 'running':
      return 'Running'
    case 'pending':
      return 'Starting'
    case 'ready_for_expert':
      return 'Ready for Sign-Off'
    case 'awaiting_human':
      return 'Needs Your Input'
    case 'shipped':
      return 'Shipped'
    case 'aborted':
      return 'Stopped'
    case 'failed':
      return 'Failed'
    default:
      return status || 'Unknown'
  }
}

function humanHeadline(run) {
  const stg = activeStageForPhase(run.phase)
  const model = shortModel(run.stages?.[stg])
  if (run.status === 'ready_for_expert') {
    const passes = run.actor_round || 1
    const files = run.files_changed || 0
    return {
      title: 'Ready for your sign-off',
      detail: `Critic approved after ${passes} pass${passes === 1 ? '' : 'es'}${files ? ` (${files} files changed)` : ''}. Review the summary or diff below, then click Ship & Merge or send follow-up guidance to refine further.`
    }
  }
  if (run.status === 'awaiting_human') {
    return {
      title: `Waiting on you (${run.human_wait?.stage || 'expert'} seat)`,
      detail: run.human_wait?.prompt || 'Provide your input below to continue the loop.'
    }
  }
  if (run.status === 'shipped') {
    return {
      title: 'Shipped and merged',
      detail: run.worktree_branch
        ? `Approved changes from ${run.worktree_branch} have been merged.`
        : 'Approved output has been finalized.'
    }
  }
  if (run.status === 'aborted') {
    return { title: 'Run stopped', detail: run.error || 'Stopped before shipping.' }
  }
  if (run.status === 'failed') {
    return { title: 'Stopped with an error', detail: run.error || 'A worker stage encountered an error.' }
  }
  switch (run.phase) {
    case 'planning':
      return {
        title: `Planner (${model}) is drafting a plan`,
        detail: 'Reading your workspace and turning your guidance into concrete tasks and a definition of done.'
      }
    case 'plan_critique':
      return {
        title: `Critic (${model}) is reviewing the plan`,
        detail: 'Checking for gaps, edge cases, and weak assumptions before any code is written.'
      }
    case 'acting':
      return {
        title: `Actor (${model}) is building in an isolated branch`,
        detail: 'Editing files and running real verification checks.'
      }
    case 'output_critique':
      return {
        title: `Critic (${model}) is verifying the output`,
        detail: 'Inspecting the real diff and tests against your original guidance with fresh eyes.'
      }
    default:
      return { title: 'EPAC loop active', detail: 'Working through refinement stages.' }
  }
}

function activeStageForPhase(phase) {
  switch (phase) {
    case 'planning':
      return 'planner'
    case 'plan_critique':
    case 'output_critique':
      return 'critic'
    case 'acting':
      return 'actor'
    case 'expert_review':
    case 'expert_question':
    case 'escalated':
      return 'expert'
    default:
      return ''
  }
}

function stageSubtext(run, key, activeStage, isRunning) {
  if (key === activeStage) {
    if (run.status === 'ready_for_expert') return 'Awaiting sign-off'
    if (run.status === 'awaiting_human') return 'Your turn'
    if (isRunning) return 'Working now…'
  }
  if (key === 'expert') {
    return run.status === 'shipped' ? 'Approved' : 'Guides & ships'
  }
  if (key === 'planner') {
    return run.plan_round > 0 ? `Plan pass ${run.plan_round}` : 'Pending'
  }
  if (key === 'actor') {
    if (run.actor_round > 0) {
      return run.files_changed ? `Pass ${run.actor_round} · ${run.files_changed} files` : `Pass ${run.actor_round}`
    }
    return 'Waiting on plan'
  }
  if (key === 'critic') {
    if (run.status === 'ready_for_expert' || run.status === 'shipped') return 'Satisfied'
    if (run.phase === 'plan_critique') return 'Checking plan'
    if (run.phase === 'output_critique') return 'Checking output'
    return 'Reviews every step'
  }
  return ''
}

function useNowTick(enabled) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!enabled) return
    const t = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(t)
  }, [enabled])
  return now
}

function useEpacRuns() {
  const qc = useQueryClient()

  useEffect(() => {
    return host.onEvent('plugin.epac.updated', () => {
      void qc.invalidateQueries({ queryKey: RUNS_QUERY_KEY })
    })
  }, [qc])

  return useQuery({
    queryKey: RUNS_QUERY_KEY,
    queryFn: async () => {
      try {
        const res = await host.request('plugin.epac.runs', { limit: 50 })
        return Array.isArray(res?.runs) ? res.runs : []
      } catch {
        return []
      }
    },
    refetchInterval: query => {
      const list = Array.isArray(query.state.data) ? query.state.data : []
      const hasActive = list.some(r => r.status === 'running' || r.background_running)
      return hasActive ? 1500 : 6000
    }
  })
}

function formatDurationMs(ms) {
  const n = Number(ms || 0)
  if (!n || n <= 0) return '—'
  if (n < 1000) return `${n}ms`
  const sec = n / 1000
  if (sec < 60) return `${sec.toFixed(sec < 10 ? 1 : 0)}s`
  const min = Math.floor(sec / 60)
  return `${min}m ${Math.round(sec % 60)}s`
}

function formatCompactTokens(n) {
  const v = Number(n || 0)
  if (!v) return ''
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M tok`
  if (v >= 1000) return `${Math.round(v / 1000)}k tok`
  return `${v} tok`
}

function _nodeStroke(status, isSelected) {
  if (isSelected) return 'var(--ui-accent)'
  if (status === 'running') return 'var(--ui-accent)'
  if (status === 'awaiting') return '#f59e0b'
  if (status === 'ok') return '#22c55e'
  if (status === 'refine') return '#f59e0b'
  if (status === 'replan' || status === 'failed') return '#ef4444'
  return 'var(--ui-stroke-tertiary)'
}

function _nodeBadge(node) {
  if (!node) return ''
  if (node.status === 'running') return '● LIVE'
  if (node.status === 'awaiting') return '● YOUR TURN'
  if (node.status === 'failed') return '✕ FAILED'
  if (node.passes > 0) {
    const dur = node.total_duration_ms ? ` · ${formatDurationMs(node.total_duration_ms)}` : ''
    return `${node.passes}x${dur}`
  }
  return 'idle'
}

/** Interactive Live BPMN / BPEL Process Flow Diagram (SVG, theme-native, click-to-filter). */
function EpacBpmnDiagram({ diagram, selectedNode, onSelectNode }) {
  if (!diagram || !diagram.nodes) return null
  const nodes = diagram.nodes
  const edges = diagram.edges || {}
  const activeEdge = edges.active_edge || ''

  const edgeStroke = (id, count = 0, highlightColor = '#f59e0b') => {
    if (activeEdge === id) return 'var(--ui-accent)'
    if (count > 0) return highlightColor
    return 'var(--ui-stroke-tertiary)'
  }

  const edgeMarker = (id, count = 0, warm = false) => {
    if (activeEdge === id) return 'url(#epac-arr-accent)'
    if (count > 0 && warm) return 'url(#epac-arr-warn)'
    return 'url(#epac-arr-muted)'
  }

  const animatedDash = id =>
    activeEdge === id ? { strokeDasharray: '6 4' } : {}

  const renderActivity = (id, x, y, w, h, rx) => {
    const n = nodes[id] || {}
    const isSel = selectedNode === id
    const stroke = _nodeStroke(n.status, isSel)
    const isLive = n.status === 'running'
    return jsxs(
      'g',
      {
        key: id,
        className: 'cursor-pointer',
        onClick: () => onSelectNode(isSel ? '' : id),
        children: [
          jsx('rect', {
            x,
            y,
            width: w,
            height: h,
            rx,
            fill: isSel || isLive ? 'var(--chrome-action-hover)' : 'var(--ui-bg-editor)',
            stroke,
            strokeWidth: isSel || isLive ? 2 : 1.25
          }),
          jsx('text', {
            x: x + w / 2,
            y: y + 18,
            textAnchor: 'middle',
            fill: 'var(--ui-text-tertiary)',
            fontSize: '9.5',
            fontWeight: '700',
            letterSpacing: '0.06em',
            children: (n.label || id).toUpperCase()
          }),
          jsx('text', {
            x: x + w / 2,
            y: y + 35,
            textAnchor: 'middle',
            fill: 'var(--ui-text-primary)',
            fontSize: '11.5',
            fontWeight: '600',
            children: shortModel(n.performer).slice(0, 17)
          }),
          jsx('text', {
            x: x + w / 2,
            y: y + 50,
            textAnchor: 'middle',
            fill: isLive ? 'var(--ui-accent)' : n.status === 'failed' ? '#ef4444' : 'var(--ui-text-tertiary)',
            fontSize: '9.5',
            children: _nodeBadge(n)
          })
        ]
      },
      id
    )
  }

  const renderGateway = (id, cx, cy, w, h) => {
    const n = nodes[id] || {}
    const isSel = selectedNode === id
    const stroke = _nodeStroke(n.status, isSel)
    const isLive = n.status === 'running'
    const hw = w / 2
    const hh = h / 2
    const pts = `${cx - hw + 14},${cy - hh} ${cx + hw - 14},${cy - hh} ${cx + hw},${cy} ${cx + hw - 14},${cy + hh} ${cx - hw + 14},${cy + hh} ${cx - hw},${cy}`
    return jsxs(
      'g',
      {
        key: id,
        className: 'cursor-pointer',
        onClick: () => onSelectNode(isSel ? '' : id),
        children: [
          jsx('polygon', {
            points: pts,
            fill: isSel || isLive ? 'var(--chrome-action-hover)' : 'var(--ui-bg-editor)',
            stroke,
            strokeWidth: isSel || isLive ? 2 : 1.25
          }),
          jsx('text', {
            x: cx,
            y: cy - 12,
            textAnchor: 'middle',
            fill: 'var(--ui-text-tertiary)',
            fontSize: '9',
            fontWeight: '700',
            letterSpacing: '0.05em',
            children: `◆ ${(n.label || id).toUpperCase()}`
          }),
          jsx('text', {
            x: cx,
            y: cy + 4,
            textAnchor: 'middle',
            fill: 'var(--ui-text-primary)',
            fontSize: '11',
            fontWeight: '600',
            children: shortModel(n.performer).slice(0, 16)
          }),
          jsx('text', {
            x: cx,
            y: cy + 19,
            textAnchor: 'middle',
            fill: isLive ? 'var(--ui-accent)' : n.status === 'ok' ? '#22c55e' : 'var(--ui-text-tertiary)',
            fontSize: '9.5',
            children: _nodeBadge(n)
          })
        ]
      },
      id
    )
  }

  return jsxs('div', {
    className: 'rounded-lg border border-(--ui-stroke-tertiary) px-2 py-1.5',
    children: [
      jsxs('div', {
        className: 'mb-1 flex items-center justify-between px-1 text-[10px] text-(--ui-text-tertiary)',
        children: [
          jsx('span', { className: 'font-semibold uppercase tracking-wider', children: 'Live Process Flow (Click any node to filter trace)' }),
          selectedNode
            ? jsx('button', {
                type: 'button',
                onClick: () => onSelectNode(''),
                className: 'text-(--ui-accent) hover:underline',
                children: `Showing ${selectedNode.replace('_', ' ')} · Clear filter`
              })
            : jsx('span', { children: 'Expert → Planner ⇌ Critic → Actor ⇌ Critic → Expert' })
        ]
      }),
      jsxs('svg', {
        viewBox: '0 0 880 184',
        preserveAspectRatio: 'xMidYMid meet',
        className: 'mx-auto w-full select-none',
        style: { height: 124, maxHeight: 124, display: 'block' },
        children: [
          jsxs('defs', {
            children: [
              jsx('marker', {
                id: 'epac-arr-muted',
                viewBox: '0 0 10 10',
                refX: '8',
                refY: '5',
                markerWidth: '6',
                markerHeight: '6',
                orient: 'auto-start-reverse',
                children: jsx('path', { d: 'M 0 1 L 10 5 L 0 9 z', fill: 'var(--ui-text-tertiary)' })
              }),
              jsx('marker', {
                id: 'epac-arr-accent',
                viewBox: '0 0 10 10',
                refX: '8',
                refY: '5',
                markerWidth: '6',
                markerHeight: '6',
                orient: 'auto-start-reverse',
                children: jsx('path', { d: 'M 0 1 L 10 5 L 0 9 z', fill: 'var(--ui-accent)' })
              }),
              jsx('marker', {
                id: 'epac-arr-warn',
                viewBox: '0 0 10 10',
                refX: '8',
                refY: '5',
                markerWidth: '6',
                markerHeight: '6',
                orient: 'auto-start-reverse',
                children: jsx('path', { d: 'M 0 1 L 10 5 L 0 9 z', fill: '#f59e0b' })
              })
            ]
          }),

          // Forward flow edges
          jsx('line', {
            x1: 126, y1: 86, x2: 162, y2: 86,
            stroke: edgeStroke('expert_to_planner', nodes.planner?.passes || 0, 'var(--ui-text-tertiary)'),
            strokeWidth: activeEdge === 'expert_to_planner' ? 2 : 1.3,
            markerEnd: edgeMarker('expert_to_planner'),
            ...animatedDash('expert_to_planner')
          }),
          jsx('line', {
            x1: 298, y1: 86, x2: 336, y2: 86,
            stroke: edgeStroke('planner_to_pcritic', nodes.plan_critic?.passes || 0, 'var(--ui-text-tertiary)'),
            strokeWidth: activeEdge === 'planner_to_pcritic' ? 2 : 1.3,
            markerEnd: edgeMarker('planner_to_pcritic'),
            ...animatedDash('planner_to_pcritic')
          }),
          jsx('line', {
            x1: 480, y1: 86, x2: 518, y2: 86,
            stroke: edgeStroke('pcritic_to_actor', nodes.actor?.passes || 0, '#22c55e'),
            strokeWidth: activeEdge === 'pcritic_to_actor' ? 2 : 1.3,
            markerEnd: edgeMarker('pcritic_to_actor'),
            ...animatedDash('pcritic_to_actor')
          }),
          jsx('line', {
            x1: 654, y1: 86, x2: 692, y2: 86,
            stroke: edgeStroke('actor_to_ocritic', nodes.output_critic?.passes || 0, 'var(--ui-text-tertiary)'),
            strokeWidth: activeEdge === 'actor_to_ocritic' ? 2 : 1.3,
            markerEnd: edgeMarker('actor_to_ocritic'),
            ...animatedDash('actor_to_ocritic')
          }),

          // Top loopback 1: Plan Critic -> Planner (refine)
          jsx('path', {
            d: 'M 408 54 C 408 18, 232 18, 232 54',
            fill: 'none',
            stroke: edgeStroke('plan_refine', edges.plan_refine_count || 0, '#f59e0b'),
            strokeWidth: (edges.plan_refine_count || 0) > 0 || activeEdge === 'plan_refine' ? 1.8 : 1,
            strokeDasharray: (edges.plan_refine_count || 0) > 0 ? undefined : '3 3',
            markerEnd: edgeMarker('plan_refine', edges.plan_refine_count || 0, true)
          }),
          jsx('text', {
            x: 320, y: 20, textAnchor: 'middle',
            fill: (edges.plan_refine_count || 0) > 0 ? '#f59e0b' : 'var(--ui-text-tertiary)',
            fontSize: '9.5', fontWeight: (edges.plan_refine_count || 0) > 0 ? '600' : '400',
            children: `refine ×${edges.plan_refine_count || 0}`
          }),

          // Top loopback 2: Output Critic -> Actor (refine)
          jsx('path', {
            d: 'M 776 54 C 776 18, 588 18, 588 54',
            fill: 'none',
            stroke: edgeStroke('actor_refine', edges.actor_refine_count || 0, '#f59e0b'),
            strokeWidth: (edges.actor_refine_count || 0) > 0 || activeEdge === 'actor_refine' ? 1.8 : 1,
            strokeDasharray: (edges.actor_refine_count || 0) > 0 ? undefined : '3 3',
            markerEnd: edgeMarker('actor_refine', edges.actor_refine_count || 0, true)
          }),
          jsx('text', {
            x: 682, y: 20, textAnchor: 'middle',
            fill: (edges.actor_refine_count || 0) > 0 ? '#f59e0b' : 'var(--ui-text-tertiary)',
            fontSize: '9.5', fontWeight: (edges.actor_refine_count || 0) > 0 ? '600' : '400',
            children: `refine ×${edges.actor_refine_count || 0}`
          }),

          // Bottom loopback 1: Output Critic -> Planner (REPLAN)
          jsx('path', {
            d: 'M 754 118 C 754 152, 232 152, 232 118',
            fill: 'none',
            stroke: (edges.replan_count || 0) > 0 ? '#ef4444' : 'var(--ui-stroke-tertiary)',
            strokeWidth: (edges.replan_count || 0) > 0 ? 1.8 : 1,
            strokeDasharray: (edges.replan_count || 0) > 0 ? undefined : '3 3',
            markerEnd: (edges.replan_count || 0) > 0 ? 'url(#epac-arr-warn)' : 'url(#epac-arr-muted)'
          }),
          jsx('text', {
            x: 493, y: 147, textAnchor: 'middle',
            fill: (edges.replan_count || 0) > 0 ? '#ef4444' : 'var(--ui-text-tertiary)',
            fontSize: '9.5',
            children: `replan ×${edges.replan_count || 0}`
          }),

          // Bottom outer return: Output Critic -> Expert (ready / steer)
          jsx('path', {
            d: 'M 800 118 C 800 176, 68 176, 68 118',
            fill: 'none',
            stroke: activeEdge === 'ocritic_to_expert' ? '#22c55e' : 'var(--ui-stroke-tertiary)',
            strokeWidth: activeEdge === 'ocritic_to_expert' ? 1.8 : 1.1,
            markerEnd: activeEdge === 'ocritic_to_expert' ? 'url(#epac-arr-accent)' : 'url(#epac-arr-muted)'
          }),
          jsx('text', {
            x: 434, y: 175, textAnchor: 'middle',
            fill: activeEdge === 'ocritic_to_expert' ? '#22c55e' : 'var(--ui-text-tertiary)',
            fontSize: '9.5', fontWeight: activeEdge === 'ocritic_to_expert' ? '600' : '400',
            children:
              (edges.steer_count || 0) > 0
                ? `✓ ready for expert · steered ×${edges.steer_count}`
                : '✓ ready for expert sign-off'
          }),

          // 5 BPMN Nodes
          renderActivity('expert', 12, 56, 114, 60, 30),
          renderActivity('planner', 164, 56, 134, 60, 10),
          renderGateway('plan_critic', 408, 86, 144, 64),
          renderActivity('actor', 520, 56, 134, 60, 10),
          renderGateway('output_critic', 776, 86, 168, 64)
        ]
      })
    ]
  })
}

function TaskProgressList({ tasks }) {
  if (!Array.isArray(tasks) || !tasks.length) return null
  const doneCount = tasks.filter(t => t.status === 'done').length
  return jsxs('div', {
    className: 'flex flex-col gap-1.5',
    children: [
      jsxs('div', {
        className: 'flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)',
        children: [
          jsx('span', { children: 'Plan Task Progress' }),
          jsx('span', { children: `${doneCount}/${tasks.length} complete` })
        ]
      }),
      ...tasks.map(t =>
        jsxs(
          'div',
          {
            key: t.id || t.index,
            className: 'flex items-start gap-2 rounded-md border border-(--ui-stroke-tertiary) px-2.5 py-1.5 text-xs',
            children: [
              t.status === 'in_progress'
                ? jsx(GlyphSpinner, { className: 'mt-0.5 shrink-0 text-(--ui-accent)', spinner: 'braille' })
                : jsx(StatusDot, {
                    className: 'mt-1.5 shrink-0',
                    tone: t.status === 'done' ? 'good' : 'muted'
                  }),
              jsxs('div', {
                className: 'min-w-0 flex-1',
                children: [
                  jsx('div', { className: 'font-medium text-foreground', children: `${t.index}. ${t.title}` }),
                  t.files?.length
                    ? jsx('div', {
                        className: 'mt-0.5 flex flex-wrap gap-1',
                        children: t.files.map((f, i) =>
                          jsx('span', { key: i, className: 'rounded border border-(--ui-stroke-tertiary) px-1 font-mono text-[10px] text-(--ui-text-tertiary)', children: f }, i)
                        )
                      })
                    : null
                ]
              })
            ]
          },
          t.id || t.index
        )
      )
    ]
  })
}

function ToolCallRow({ call }) {
  const [open, setOpen] = useState(false)
  return jsxs('div', {
    className: 'border-b border-(--ui-stroke-tertiary)/50 last:border-b-0',
    children: [
      jsxs('button', {
        type: 'button',
        onClick: () => setOpen(v => !v),
        className: 'flex w-full items-center justify-between gap-2 px-2 py-1.5 text-left font-mono text-[11px] hover:bg-(--chrome-action-hover)/50',
        children: [
          jsxs('div', {
            className: 'flex min-w-0 items-center gap-1.5',
            children: [
              call.status === 'running'
                ? jsx(GlyphSpinner, { className: 'shrink-0 text-(--ui-accent)', spinner: 'braille' })
                : jsx(StatusDot, { className: 'shrink-0', tone: call.is_error ? 'bad' : 'good' }),
              jsx('span', { className: 'shrink-0 font-semibold text-foreground', children: call.name }),
              jsx('span', { className: 'truncate text-(--ui-text-tertiary)', children: call.input_summary || '' })
            ]
          }),
          jsxs('div', {
            className: 'flex shrink-0 items-center gap-2',
            children: [
              typeof call.offset_pct === 'number'
                ? jsx('div', {
                    className: 'relative overflow-hidden rounded bg-(--ui-stroke-tertiary)/30',
                    style: { width: 56, height: 6 },
                    children: jsx('div', {
                      style: {
                        position: 'absolute',
                        left: `${Math.max(0, Math.min(95, call.offset_pct))}%`,
                        width: `${Math.max(4, Math.min(100 - call.offset_pct, call.width_pct || 4))}%`,
                        top: 0,
                        bottom: 0,
                        borderRadius: 2,
                        background: call.is_error ? '#ef4444' : 'var(--ui-accent)'
                      }
                    })
                  })
                : null,
              jsx('span', {
                className: 'shrink-0 text-[10px] text-(--ui-text-tertiary)',
                style: { minWidth: 38, textAlign: 'right' },
                children: call.duration_ms ? formatDurationMs(call.duration_ms) : call.status === 'running' ? 'live' : ''
              })
            ]
          })
        ]
      }),
      open
        ? jsxs('div', {
            className: 'border-t border-(--ui-stroke-tertiary)/40 bg-(--chrome-action-hover)/30 px-2.5 py-2 font-mono text-[10px]',
            children: [
              jsx('div', { className: 'text-(--ui-text-tertiary)', children: 'Input:' }),
              jsx('pre', {
                className: 'mt-0.5 max-h-36 overflow-auto whitespace-pre-wrap break-all text-foreground',
                children: JSON.stringify(call.input || {}, null, 2)
              }),
              call.output_preview
                ? jsxs('div', {
                    className: 'mt-1.5',
                    children: [
                      jsx('div', { className: 'text-(--ui-text-tertiary)', children: 'Output:' }),
                      jsx('pre', {
                        className: 'mt-0.5 max-h-48 overflow-auto whitespace-pre-wrap break-all text-(--ui-text-secondary)',
                        children: call.output_preview
                      })
                    ]
                  })
                : null
            ]
          })
        : null
    ]
  })
}

function SpanDetailInspector({ span, taskProgress, onOpenFile }) {
  const [showPrompt, setShowPrompt] = useState(false)
  if (!span) {
    return jsx('div', {
      className: 'flex h-full items-center justify-center p-4 text-xs text-(--ui-text-tertiary)',
      children: 'Select any step in the trace waterfall to inspect its summary, findings, and tool calls.'
    })
  }

  const d = span.details || {}
  const tools = Array.isArray(span.tool_calls) ? span.tool_calls : []

  return jsxs('div', {
    className: 'flex h-full flex-col gap-3 overflow-y-auto pr-1',
    children: [
      // Span Header
      jsxs('div', {
        className: 'rounded-md border border-(--ui-stroke-tertiary) p-3',
        children: [
          jsxs('div', {
            className: 'flex items-center justify-between gap-2',
            children: [
              jsxs('div', {
                className: 'flex items-center gap-2',
                children: [
                  span.status === 'running'
                    ? jsx(GlyphSpinner, { className: 'text-(--ui-accent)', spinner: 'braille' })
                    : jsx(StatusDot, {
                        tone:
                          span.status === 'ok'
                            ? 'good'
                            : span.status === 'failed' || span.status === 'replan'
                            ? 'bad'
                            : 'warn'
                      }),
                  jsx('span', { className: 'text-xs font-semibold text-foreground', children: span.label })
                ]
              }),
              jsx(Badge, { variant: 'outline', children: shortModel(span.performer) })
            ]
          }),
          jsxs('div', {
            className: 'mt-1.5 flex flex-wrap items-center gap-3 text-[11px] text-(--ui-text-tertiary)',
            children: [
              jsx('span', { children: `Cycle ${span.cycle}` }),
              span.duration_ms ? jsx('span', { children: `Duration: ${formatDurationMs(span.duration_ms)}` }) : null,
              tools.length ? jsx('span', { children: `Tools: ${tools.length}` }) : null,
              span.tokens?.total
                ? jsx('span', {
                    children: `Tokens: ${span.tokens.total.toLocaleString()}${span.tokens.cache_hit_pct ? ` (${span.tokens.cache_hit_pct}% cached)` : ''}`
                  })
                : null
            ]
          }),
          span.session_id
            ? jsx('div', { className: 'mt-1 font-mono text-[10px] text-(--ui-text-tertiary)', children: `Session: ${span.session_id}` })
            : null
        ]
      }),

      // Guidance span
      span.kind === 'guidance' && d.guidance_text
        ? jsxs('div', {
            className: 'rounded-md border border-(--ui-stroke-tertiary) p-3',
            children: [
              jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Verbatim Expert Guidance (North Star)' }),
              jsx('p', { className: 'mt-1.5 whitespace-pre-wrap text-xs leading-relaxed text-foreground', children: d.guidance_text })
            ]
          })
        : null,

      // Planner span
      span.kind === 'plan' ? jsx(PlanCards, { plan: { ...d, cycle: span.cycle, plan_round: span.round_num } }) : null,

      // Actor span
      span.kind === 'act'
        ? jsxs('div', {
            className: 'flex flex-col gap-3',
            children: [
              jsxs('div', {
                className: 'rounded-md border border-(--ui-stroke-tertiary) p-3',
                children: [
                  jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Actor Summary' }),
                  jsx('p', { className: 'mt-1 text-xs leading-relaxed text-foreground', children: d.summary || span.headline }),
                  d.notes ? jsx('p', { className: 'mt-1.5 text-[11px] text-(--ui-text-secondary)', children: d.notes }) : null,
                  d.files?.length
                    ? jsx('div', {
                        className: 'mt-2 flex flex-wrap gap-1.5',
                        children: d.files.map((f, i) =>
                          jsx(
                            'button',
                            {
                              key: i,
                              type: 'button',
                              onClick: () => onOpenFile(f.path),
                              className: 'rounded border border-(--ui-stroke-tertiary) px-2 py-0.5 font-mono text-[11px] hover:border-(--ui-accent)',
                              children: `${f.action === 'created' ? '+' : 'M'} ${f.path} (+${f.lines_added}${f.lines_removed ? `/-${f.lines_removed}` : ''})`
                            },
                            i
                          )
                        )
                      })
                    : null
                ]
              }),
              d.checks?.length
                ? jsxs('div', {
                    className: 'flex flex-col gap-1',
                    children: [
                      jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Verification Checks' }),
                      ...d.checks.map((chk, i) =>
                        jsxs(
                          'div',
                          {
                            key: i,
                            className: 'flex items-start gap-2 rounded-md border border-(--ui-stroke-tertiary) px-2.5 py-1.5 text-xs',
                            children: [
                              jsx(StatusDot, { className: 'mt-1.5 shrink-0', tone: chk.passed ? 'good' : 'bad' }),
                              jsxs('div', {
                                className: 'min-w-0',
                                children: [
                                  jsx('div', { className: 'font-medium text-foreground', children: `${chk.name} — ${chk.summary || (chk.passed ? 'passed' : 'failed')}` }),
                                  chk.command ? jsx('div', { className: 'truncate font-mono text-[10px] text-(--ui-text-tertiary)', children: chk.command }) : null
                                ]
                              })
                            ]
                          },
                          i
                        )
                      )
                    ]
                  })
                : null,
              jsx(TaskProgressList, { tasks: taskProgress })
            ]
          })
        : null,

      // Critic span (plan or output)
      span.kind === 'plan_critique' || span.kind === 'output_critique'
        ? jsxs('div', {
            className: 'flex flex-col gap-3',
            children: [
              jsxs('div', {
                className: 'rounded-md border border-(--ui-stroke-tertiary) p-3',
                children: [
                  jsxs('div', {
                    className: 'flex items-center justify-between',
                    children: [
                      jsx('span', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Critic Verdict' }),
                      jsx(Badge, { variant: 'outline', children: (d.verdict || '').toUpperCase() })
                    ]
                  }),
                  jsx('p', { className: 'mt-1.5 text-xs leading-relaxed text-foreground', children: d.rationale || span.headline }),
                  d.feedback
                    ? jsxs('div', {
                        className: 'mt-2 rounded bg-(--chrome-action-hover)/50 p-2 text-[11px] text-(--ui-text-secondary)',
                        children: [jsx('strong', { children: 'Feedback sent back: ' }), d.feedback]
                      })
                    : null
                ]
              }),
              d.must_fix?.length
                ? jsxs('div', {
                    className: 'flex flex-col gap-1.5',
                    children: [
                      jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-destructive', children: `Blocking MUST_FIX Findings (${d.must_fix.length})` }),
                      ...d.must_fix.map((f, i) =>
                        jsxs(
                          'div',
                          {
                            key: i,
                            className: 'rounded-md border border-destructive/40 bg-destructive/5 p-2.5 text-xs',
                            children: [
                              jsxs('div', {
                                className: 'font-medium text-foreground',
                                children: [
                                  f.location ? jsx('span', { className: 'mr-1.5 font-mono text-[11px] text-destructive', children: f.location }) : null,
                                  f.message
                                ]
                              }),
                              f.suggested_fix
                                ? jsx('div', { className: 'mt-1 text-[11px] text-(--ui-text-secondary)', children: `Fix: ${f.suggested_fix}` })
                                : null
                            ]
                          },
                          i
                        )
                      )
                    ]
                  })
                : null,
              d.guidance_checks?.length
                ? jsxs('div', {
                    className: 'flex flex-col gap-1',
                    children: [
                      jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: `Guidance Checks (${d.guidance_checks.length})` }),
                      ...d.guidance_checks.map((row, i) =>
                        jsxs(
                          'div',
                          {
                            key: i,
                            className: 'flex items-start gap-2 rounded border border-(--ui-stroke-tertiary) px-2 py-1.5 text-[11px]',
                            children: [
                              jsx(StatusDot, { className: 'mt-1 shrink-0', tone: row.status === 'pass' ? 'good' : row.status === 'fail' ? 'bad' : 'warn' }),
                              jsxs('div', {
                                children: [
                                  jsx('div', { className: 'font-medium text-foreground', children: row.criterion }),
                                  row.evidence ? jsx('div', { className: 'text-[10px] text-(--ui-text-tertiary)', children: row.evidence }) : null
                                ]
                              })
                            ]
                          },
                          i
                        )
                      )
                    ]
                  })
                : null,
              d.suggestions?.length
                ? jsxs('div', {
                    className: 'flex flex-col gap-1',
                    children: [
                      jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: `Non-blocking Notes (${d.suggestions.length})` }),
                      ...d.suggestions.map((s, i) =>
                        jsx('div', { key: i, className: 'text-[11px] text-(--ui-text-secondary)', children: `• ${s.location ? s.location + ' — ' : ''}${s.message}` }, i)
                      )
                    ]
                  })
                : null
            ]
          })
        : null,

      // Running live text preview
      span.status === 'running' && d.text_preview
        ? jsxs('div', {
            className: 'rounded-md border border-(--ui-stroke-tertiary) p-2.5',
            children: [
              jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-accent)', children: 'Live Worker Output' }),
              jsx('pre', { className: 'mt-1 whitespace-pre-wrap font-mono text-[11px] text-(--ui-text-secondary)', children: d.text_preview })
            ]
          })
        : null,

      // Lifecycle event fallback
      !['guidance', 'plan', 'act', 'plan_critique', 'output_critique'].includes(span.kind) && span.status !== 'running'
        ? jsx('div', {
            className: 'rounded-md border border-(--ui-stroke-tertiary) p-3 text-xs text-foreground',
            children: d.summary || span.headline
          })
        : null,

      // Complete Tool Call Trace
      tools.length
        ? jsxs('div', {
            className: 'flex flex-col gap-1',
            children: [
              jsx('div', {
                className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)',
                children: `Complete Tool Call Trace (${tools.length} calls — click any row to inspect)`
              }),
              jsx('div', {
                className: 'overflow-hidden rounded-md border border-(--ui-stroke-tertiary)',
                children: tools.map((call, idx) => jsx(ToolCallRow, { call }, call.id || idx))
              })
            ]
          })
        : null,

      // Prompt Forensics (collapsed by default)
      span.prompt_preview
        ? jsxs('div', {
            className: 'rounded-md border border-(--ui-stroke-tertiary) p-2.5',
            children: [
              jsx('button', {
                type: 'button',
                onClick: () => setShowPrompt(v => !v),
                className: 'text-[11px] font-medium text-(--ui-text-tertiary) hover:text-foreground',
                children: showPrompt ? '▾ Hide worker prompt' : '▸ Inspect exact prompt sent to this stage'
              }),
              showPrompt
                ? jsx('pre', {
                    className: 'mt-2 max-h-64 overflow-auto whitespace-pre-wrap font-mono text-[10px] text-(--ui-text-secondary)',
                    children: span.prompt_preview
                  })
                : null
            ]
          })
        : null
    ]
  })
}

function _waterfallBarColor(sp) {
  if (sp.status === 'running') return 'var(--ui-accent)'
  if (sp.status === 'failed' || sp.status === 'replan') return '#ef4444'
  if (sp.status === 'refine') return '#f59e0b'
  if (sp.node === 'planner') return '#6366f1'
  if (sp.node === 'actor') return '#3b82f6'
  if (sp.node === 'plan_critic' || sp.node === 'output_critic') return '#22c55e'
  return '#10b981'
}

function TraceExplorer({ trace, nodeFilter, onClearFilter, onOpenFile, wide }) {
  const [selectedSpanId, setSelectedSpanId] = useState('')
  const allSpans = Array.isArray(trace?.spans) ? trace.spans : []
  const filtered = nodeFilter ? allSpans.filter(s => s.node === nodeFilter) : allSpans
  const totalDur = Math.max(1, Number(trace?.total_duration_ms || trace?.max_duration_ms || 1))
  const selectedSpan =
    filtered.find(s => s.span_id === selectedSpanId) ||
    filtered[filtered.length - 1] ||
    null

  if (!allSpans.length) {
    return jsx('div', {
      className: 'rounded-md border border-(--ui-stroke-tertiary) p-4 text-xs text-(--ui-text-tertiary)',
      children: 'Waiting for first EPAC trace events…'
    })
  }

  return jsxs('div', {
    className: cn('flex h-full gap-3 overflow-hidden', wide ? 'flex-row' : 'flex-col'),
    children: [
      // Left: True Gantt-Style Execution Trace Waterfall (cascading timeline + ruler!)
      jsxs('div', {
        className: cn('flex flex-col gap-1.5 overflow-y-auto pr-1', wide ? 'shrink-0 border-r border-(--ui-stroke-tertiary) pr-2.5' : 'shrink-0'),
        style: wide ? { width: 350, minWidth: 350, maxWidth: 350, flexShrink: 0 } : { maxHeight: 220 },
        children: [
          jsxs('div', {
            className: 'flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)',
            children: [
              jsx('span', { children: `Execution Waterfall (${filtered.length} steps)` }),
              nodeFilter
                ? jsx('button', {
                    type: 'button',
                    onClick: onClearFilter,
                    className: 'text-(--ui-accent) hover:underline',
                    children: 'Show all'
                  })
                : jsx('span', { className: 'font-mono font-normal normal-case', children: formatDurationMs(totalDur) })
            ]
          }),
          // Shared Waterfall Time Ruler (0s -> 25% -> 50% -> 75% -> Total)
          jsxs('div', {
            className: 'flex items-center justify-between rounded border border-(--ui-stroke-tertiary)/60 bg-(--chrome-action-hover)/30 px-2 py-1 font-mono text-[9.5px] text-(--ui-text-tertiary)',
            children: [
              jsx('span', { children: '0s' }),
              jsx('span', { children: formatDurationMs(Math.round(totalDur * 0.25)) }),
              jsx('span', { children: formatDurationMs(Math.round(totalDur * 0.5)) }),
              jsx('span', { children: formatDurationMs(Math.round(totalDur * 0.75)) }),
              jsx('span', { children: formatDurationMs(totalDur) })
            ]
          }),
          ...filtered.map(sp => {
            const isSel = selectedSpan && sp.span_id === selectedSpan.span_id
            const offsetPct = Math.max(0, Math.min(97, Number(sp.offset_pct || 0)))
            const rawWidth = Number(sp.width_pct || 0)
            const barWidth = sp.duration_ms > 0 ? Math.max(2.5, Math.min(100 - offsetPct, rawWidth)) : 0
            const barColor = _waterfallBarColor(sp)
            return jsxs(
              'button',
              {
                key: sp.span_id,
                type: 'button',
                onClick: () => setSelectedSpanId(sp.span_id),
                className: cn(
                  'flex flex-col gap-1 rounded-md border px-2 py-1.5 text-left transition-colors',
                  isSel
                    ? 'border-(--ui-accent) bg-(--chrome-action-hover)'
                    : 'border-(--ui-stroke-tertiary) hover:bg-(--chrome-action-hover)/40'
                ),
                children: [
                  jsxs('div', {
                    className: 'flex items-center justify-between gap-2',
                    children: [
                      jsxs('div', {
                        className: 'flex min-w-0 items-center gap-1.5',
                        children: [
                          sp.status === 'running'
                            ? jsx(GlyphSpinner, { className: 'shrink-0 text-(--ui-accent)', spinner: 'braille' })
                            : jsx(StatusDot, {
                                className: 'shrink-0',
                                tone:
                                  sp.status === 'ok'
                                    ? 'good'
                                    : sp.status === 'failed' || sp.status === 'replan'
                                    ? 'bad'
                                    : 'warn'
                              }),
                          jsx('span', { className: 'truncate text-[11px] font-semibold text-foreground', children: sp.label }),
                          jsx('span', { className: 'shrink-0 text-[10px] text-(--ui-text-tertiary)', children: `c${sp.cycle}` })
                        ]
                      }),
                      jsxs('div', {
                        className: 'flex shrink-0 items-center gap-1.5 text-[10px] text-(--ui-text-tertiary)',
                        children: [
                          sp.tool_calls?.length ? jsx('span', { children: `${sp.tool_calls.length}t` }) : null,
                          sp.duration_ms ? jsx('span', { className: 'font-mono', children: formatDurationMs(sp.duration_ms) }) : null
                        ]
                      })
                    ]
                  }),
                  // True Gantt Waterfall Track with 25/50/75% gridlines and offset span bar or milestone diamond!
                  jsxs('div', {
                    className: 'relative overflow-hidden rounded bg-(--ui-stroke-tertiary)/25',
                    style: { height: 10, width: '100%' },
                    children: [
                      jsx('div', { style: { position: 'absolute', left: '25%', top: 0, bottom: 0, width: 1, background: 'var(--ui-stroke-tertiary)', opacity: 0.45 } }),
                      jsx('div', { style: { position: 'absolute', left: '50%', top: 0, bottom: 0, width: 1, background: 'var(--ui-stroke-tertiary)', opacity: 0.45 } }),
                      jsx('div', { style: { position: 'absolute', left: '75%', top: 0, bottom: 0, width: 1, background: 'var(--ui-stroke-tertiary)', opacity: 0.45 } }),
                      barWidth > 0
                        ? jsx('div', {
                            style: {
                              position: 'absolute',
                              left: `${offsetPct}%`,
                              width: `${barWidth}%`,
                              top: 1,
                              bottom: 1,
                              borderRadius: 3,
                              background: barColor
                            }
                          })
                        : jsx('div', {
                            title: 'Milestone event',
                            style: {
                              position: 'absolute',
                              left: `calc(${offsetPct}% - 3px)`,
                              top: 2,
                              width: 6,
                              height: 6,
                              transform: 'rotate(45deg)',
                              background: barColor
                            }
                          })
                    ]
                  }),
                  jsxs('div', {
                    className: 'flex items-center justify-between gap-2 text-[10px] text-(--ui-text-secondary)',
                    children: [
                      jsx('span', { className: 'truncate', children: sp.headline }),
                      sp.tokens?.total
                        ? jsx('span', { className: 'shrink-0 text-(--ui-text-tertiary)', children: formatCompactTokens(sp.tokens.total) })
                        : null
                    ]
                  })
                ]
              },
              sp.span_id
            )
          })
        ]
      }),

      // Right: Selected Step Inspector
      jsx('div', {
        className: 'min-w-0 flex-1 overflow-hidden',
        style: { minWidth: 0, flex: '1 1 0%' },
        children: jsx(SpanDetailInspector, {
          span: selectedSpan,
          taskProgress: trace?.task_progress || [],
          onOpenFile
        })
      })
    ]
  })
}

function StageStrip({ run, isRunning, compact = false }) {
  const activeStage = activeStageForPhase(run.phase)
  const stages = [
    ['1. Expert', 'expert'],
    ['2. Planner', 'planner'],
    ['3. Actor', 'actor'],
    ['4. Critic', 'critic']
  ]
  return jsx('div', {
    className: cn('grid gap-1.5', compact ? 'grid-cols-2 sm:grid-cols-4' : 'grid-cols-4'),
    children: stages.map(([label, key]) => {
      const isActive =
        key === activeStage &&
        (isRunning || run.status === 'ready_for_expert' || run.status === 'awaiting_human')
      return jsxs(
        'div',
        {
          key,
          className: cn(
            'rounded-md border px-2.5 py-2 transition-colors',
            isActive
              ? 'border-(--ui-accent) bg-(--chrome-action-hover)'
              : 'border-(--ui-stroke-tertiary)'
          ),
          children: [
            jsxs('div', {
              className: 'flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)',
              children: [
                jsx('span', { children: label }),
                isActive && isRunning
                  ? jsx(GlyphSpinner, { className: 'text-(--ui-accent)', spinner: 'braille' })
                  : isActive
                  ? jsx(StatusDot, { tone: statusTone(run.status) })
                  : null
              ]
            }),
            jsx('div', {
              className: 'mt-0.5 truncate text-xs font-medium text-foreground',
              title: run.stages?.[key] || '',
              children: shortModel(run.stages?.[key])
            }),
            jsx('div', {
              className: 'mt-0.5 truncate text-[10px] text-(--ui-text-tertiary)',
              children: stageSubtext(run, key, activeStage, isRunning)
            })
          ]
        },
        key
      )
    })
  })
}

function PlanCards({ plan }) {
  if (!plan) {
    return jsx('div', {
      className: 'rounded-md border border-(--ui-stroke-tertiary) p-3 text-xs text-(--ui-text-tertiary)',
      children: 'Planner has not published a plan yet.'
    })
  }
  const tasks = Array.isArray(plan.tasks) ? plan.tasks : []
  const dod = Array.isArray(plan.definition_of_done) ? plan.definition_of_done : []
  const decisions = Array.isArray(plan.design_decisions) ? plan.design_decisions : []
  const risks = Array.isArray(plan.risks) ? plan.risks : []

  return jsxs('div', {
    className: 'flex flex-col gap-4 pb-2',
    children: [
      jsxs('div', {
        className: 'rounded-md border border-(--ui-stroke-tertiary) p-3',
        children: [
          jsxs('div', {
            className: 'flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)',
            children: [
              jsx('span', { children: 'Approach Summary' }),
              jsx('span', { children: `Cycle ${plan.cycle || 1} · Plan pass ${plan.plan_round || 1}` })
            ]
          }),
          jsx('p', { className: 'mt-1.5 text-xs leading-relaxed text-foreground', children: plan.summary })
        ]
      }),

      dod.length
        ? jsxs('div', {
            className: 'flex flex-col gap-1.5',
            children: [
              jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Definition of Done' }),
              ...dod.map((item, idx) =>
                jsxs(
                  'div',
                  {
                    key: idx,
                    className: 'flex items-start gap-2 rounded-md border border-(--ui-stroke-tertiary) px-2.5 py-1.5 text-xs text-(--ui-text-secondary)',
                    children: [
                      jsx(StatusDot, { className: 'mt-1.5 shrink-0', tone: 'good' }),
                      jsx('span', { children: item })
                    ]
                  },
                  idx
                )
              )
            ]
          })
        : null,

      tasks.length
        ? jsxs('div', {
            className: 'flex flex-col gap-2',
            children: [
              jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: `Tasks (${tasks.length})` }),
              ...tasks.map((task, idx) =>
                jsxs(
                  'div',
                  {
                    key: task.id || idx,
                    className: 'rounded-md border border-(--ui-stroke-tertiary) p-3',
                    children: [
                      jsx('div', { className: 'text-xs font-semibold text-foreground', children: `${idx + 1}. ${task.title}` }),
                      task.description
                        ? jsx('p', { className: 'mt-1 text-xs leading-relaxed text-(--ui-text-secondary)', children: task.description })
                        : null,
                      Array.isArray(task.files) && task.files.length
                        ? jsx('div', {
                            className: 'mt-2 flex flex-wrap gap-1',
                            children: task.files.map((f, i) =>
                              jsx(Badge, { key: i, variant: 'outline', children: f }, i)
                            )
                          })
                        : null,
                      task.verification
                        ? jsxs('div', {
                            className: 'mt-2 text-[11px] text-(--ui-text-tertiary)',
                            children: [jsx('strong', { children: 'Verify: ' }), task.verification]
                          })
                        : null
                    ]
                  },
                  task.id || idx
                )
              )
            ]
          })
        : null,

      decisions.length
        ? jsxs('div', {
            className: 'flex flex-col gap-1',
            children: [
              jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Design Decisions' }),
              ...decisions.map((d, i) =>
                jsx('div', { key: i, className: 'text-xs text-(--ui-text-secondary)', children: `• ${d}` }, i)
              )
            ]
          })
        : null,

      risks.length
        ? jsxs('div', {
            className: 'flex flex-col gap-1',
            children: [
              jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Risks & Edge Cases' }),
              ...risks.map((r, i) =>
                jsx('div', { key: i, className: 'text-xs text-(--ui-text-secondary)', children: `• ${r}` }, i)
              )
            ]
          })
        : null
    ]
  })
}

function ColorDiff({ diffText }) {
  if (!diffText) {
    return jsx('div', {
      className: 'rounded-md border border-(--ui-stroke-tertiary) p-3 text-xs text-(--ui-text-tertiary)',
      children: 'No code or document changes captured yet — waiting for Actor to finish a pass.'
    })
  }
  const lines = String(diffText).split('\n')
  return jsx('div', {
    className: 'rounded-md border border-(--ui-stroke-tertiary) p-2 font-mono text-[11px] leading-relaxed',
    children: lines.map((line, i) => {
      let cls = 'text-(--ui-text-secondary)'
      if (line.startsWith('+++') || line.startsWith('---') || line.startsWith('diff --git')) {
        cls = 'font-semibold text-foreground'
      } else if (line.startsWith('@@')) {
        cls = 'text-(--ui-accent)'
      } else if (line.startsWith('+')) {
        cls = 'bg-emerald-500/10 text-emerald-400'
      } else if (line.startsWith('-')) {
        cls = 'bg-destructive/10 text-destructive'
      }
      return jsx('div', { key: i, className: cn('whitespace-pre-wrap break-all px-1', cls), children: line || ' ' }, i)
    })
  })
}

function EpacChip() {
  const { data: runs = [] } = useEpacRuns()
  const active =
    runs.find(r => r.status === 'running' || r.background_running) ||
    runs.find(r => r.status === 'ready_for_expert' || r.status === 'awaiting_human') ||
    runs[0]

  const isRunning = Boolean(active && (active.status === 'running' || active.background_running))
  const now = useNowTick(isRunning)

  let label = 'EPAC'
  let tip = 'Open EPAC Live Monitor'
  let tone = 'muted'

  if (active) {
    tone = statusTone(active.status)
    const live = active.live || {}
    if (isRunning) {
      const stg = live.stage || activeStageForPhase(active.phase) || active.phase
      const perf = shortModel(live.performer || active.stages?.[stg] || '')
      const elapsed = formatElapsed(live.stage_started_at_ms, now)
      label = `EPAC · ${stg} (${perf})${elapsed ? ' ' + elapsed : ''}`
      tip = live.last_activity || active.title
    } else if (active.status === 'ready_for_expert') {
      label = `EPAC · Ready: ${active.title.slice(0, 26)}`
      tip = `Ready for sign-off — click to review & ship`
    } else if (active.status === 'awaiting_human') {
      label = `EPAC · Needs you`
      tip = active.human_wait?.prompt || active.title
    } else {
      label = `EPAC · ${humanStatusLabel(active.status)}`
      tip = active.title
    }
  }

  return jsx(Tip, {
    label: tip,
    children: jsx('button', {
      type: 'button',
      className: cn(
        'inline-flex h-full items-center gap-1.5 px-2 text-[0.6875rem] transition-colors',
        'text-(--ui-text-secondary) hover:bg-(--chrome-action-hover) hover:text-foreground'
      ),
      onClick: () => {
        haptic('tap')
        openRunInMonitor(active?.run_id || '')
      },
      children: jsxs('span', {
        className: 'inline-flex items-center gap-1.5',
        children: [
          isRunning
            ? jsx(GlyphSpinner, { className: 'text-(--ui-accent)', spinner: 'braille' })
            : jsx(StatusDot, { tone }),
          jsx('span', { className: 'truncate', style: { maxWidth: 260 }, children: label })
        ]
      })
    })
  })
}

/** Live auto-updating EPAC summary card embedded RIGHT INSIDE the chat session via `::epac{id="..."}`. */
function InlineEpacDirective({ attrs }) {
  const runId = (attrs?.id || attrs?.run || 'latest').trim()
  const qc = useQueryClient()
  const { data: runs = [] } = useEpacRuns()
  const [steerText, setSteerText] = useState('')
  const [showChecks, setShowChecks] = useState(false)
  const [showHistory, setShowHistory] = useState(false)
  const [busyAction, setBusyAction] = useState(false)

  const run = runId === 'latest' ? runs[0] : runs.find(r => r.run_id === runId) || runs[0]
  const isRunning = Boolean(run && (run.status === 'running' || run.background_running))
  const now = useNowTick(isRunning)

  if (!run) {
    return jsx('div', {
      className: 'my-2 rounded-lg border border-(--ui-stroke-tertiary) p-3 text-xs text-(--ui-text-tertiary)',
      children: 'Loading live EPAC run…'
    })
  }

  const live = run.live || {}
  const headline = humanHeadline(run)
  const elapsed = isRunning ? formatElapsed(live.stage_started_at_ms, now) : ''
  const activityTail = Array.isArray(live.activity_tail) ? live.activity_tail.slice(-4).reverse() : []
  const recentLog = Array.isArray(run.refinement_log) ? run.refinement_log : []
  const files = Array.isArray(run.files) ? run.files : []
  const previewFiles = Array.isArray(run.preview_files) ? run.preview_files : []
  const checks = Array.isArray(run.checks) ? run.checks : []
  const passedChecks = checks.filter(c => c.passed).length
  const guidanceChecks = Array.isArray(run.guidance_checks) ? run.guidance_checks : []
  const passedGuidance = guidanceChecks.filter(c => c.status === 'pass').length
  const suggestions = Array.isArray(run.suggestions) ? run.suggestions : []

  async function doAction(action, extra = {}) {
    if (busyAction) return
    setBusyAction(true)
    haptic('tap')
    try {
      await host.request('plugin.epac.action', { run_id: run.run_id, action, ...extra })
      if (action === 'steer') setSteerText('')
      if (action !== 'open') {
        await qc.invalidateQueries({ queryKey: RUNS_QUERY_KEY })
      }
    } catch (err) {
      host.notify({ kind: 'error', message: `EPAC ${action} failed: ${err?.message || err}` })
    } finally {
      setBusyAction(false)
    }
  }

  return jsxs('div', {
    className: 'my-2 flex flex-col gap-2.5 rounded-lg border border-(--ui-stroke-tertiary) p-3.5 text-xs text-foreground',
    children: [
      jsxs('div', {
        className: 'flex items-start justify-between gap-2',
        children: [
          jsxs('div', {
            className: 'min-w-0',
            children: [
              jsxs('div', {
                className: 'flex items-center gap-2',
                children: [
                  isRunning
                    ? jsx(GlyphSpinner, { className: 'text-(--ui-accent)', spinner: 'braille' })
                    : jsx(StatusDot, { tone: statusTone(run.status) }),
                  jsx('span', { className: 'truncate text-sm font-semibold', children: run.title })
                ]
              }),
              jsx('div', { className: 'mt-0.5 text-[11px] text-(--ui-text-secondary)', children: headline.title })
            ]
          }),
          jsxs('div', {
            className: 'flex shrink-0 items-center gap-1.5',
            children: [
              elapsed ? jsx('span', { className: 'text-[11px] text-(--ui-accent)', children: elapsed }) : null,
              jsx(Badge, { variant: 'outline', children: humanStatusLabel(run.status) })
            ]
          })
        ]
      }),

      jsx(StageStrip, { run, isRunning, compact: true }),

      run.status === 'failed'
        ? jsxs('div', {
            className: 'rounded-md border border-destructive/50 bg-destructive/10 p-2.5 text-xs',
            children: [
              jsx('div', {
                className: 'font-semibold text-destructive',
                children: `${failedStageLabel(run)} stopped with an error`
              }),
              jsx('div', {
                className: 'mt-1 whitespace-pre-wrap break-words text-[11px] text-foreground',
                children: run.error || 'Worker exited unexpectedly without returning its final summary.'
              }),
              jsx('div', {
                className: 'mt-1.5 text-[11px] text-(--ui-text-secondary)',
                children: `Your approved plan and any files already written are saved. Click Retry ${failedStageLabel(run)} below to resume right where it left off.`
              })
            ]
          })
        : null,

      isRunning && live.last_activity
        ? jsxs('div', {
            className: 'rounded-md border border-(--ui-stroke-tertiary) px-2.5 py-2 font-mono text-[11px]',
            children: [
              jsx('div', { className: 'text-foreground', children: live.last_activity }),
              ...activityTail.slice(1, 3).map((ev, i) =>
                jsx('div', { key: i, className: 'truncate text-[10px] text-(--ui-text-tertiary)', children: `${ev.stage}: ${ev.text}` }, i)
              )
            ]
          })
        : null,

      !isRunning && (run.output_summary || run.critic_rationale || files.length)
        ? jsxs('div', {
            className: 'flex flex-col gap-2 rounded-md border border-(--ui-stroke-tertiary) p-3',
            children: [
              // What Was Built
              run.output_summary
                ? jsxs('div', {
                    children: [
                      jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'What Was Built' }),
                      jsx('p', { className: 'mt-1 text-xs leading-relaxed text-foreground', children: run.output_summary })
                    ]
                  })
                : null,

              // Files changed + verification chips
              files.length || checks.length
                ? jsxs('div', {
                    className: 'flex flex-wrap items-center gap-1.5',
                    children: [
                      ...files.map((f, i) =>
                        jsx(
                          'button',
                          {
                            key: i,
                            type: 'button',
                            title: `Click to open ${f.path}`,
                            onClick: () => void doAction('open', { file: f.path }),
                            className: 'inline-flex items-center gap-1 rounded border border-(--ui-stroke-tertiary) px-2 py-0.5 font-mono text-[11px] text-foreground hover:border-(--ui-accent) hover:bg-(--chrome-action-hover)',
                            children: `${f.action === 'created' ? '+' : f.action === 'deleted' ? '-' : 'M'} ${f.path} (+${f.lines_added}${f.lines_removed ? `/-${f.lines_removed}` : ''})`
                          },
                          i
                        )
                      ),
                      checks.length
                        ? jsx(Badge, {
                            variant: 'outline',
                            children: `${passedChecks}/${checks.length} tests passed`
                          })
                        : null,
                      guidanceChecks.length
                        ? jsx(Badge, {
                            variant: 'outline',
                            children: `${passedGuidance}/${guidanceChecks.length} requirements verified`
                          })
                        : null
                    ]
                  })
                : null,

              // Critic verdict summary
              run.critic_rationale
                ? jsxs('div', {
                    className: 'border-t border-(--ui-stroke-tertiary) pt-2',
                    children: [
                      jsxs('div', {
                        className: 'flex items-center justify-between',
                        children: [
                          jsx('span', {
                            className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)',
                            children: `Critic Review (${shortModel(run.stages?.critic)})`
                          }),
                          guidanceChecks.length || suggestions.length
                            ? jsx('button', {
                                type: 'button',
                                onClick: () => setShowChecks(v => !v),
                                className: 'text-[11px] text-(--ui-accent) hover:underline',
                                children: showChecks
                                  ? 'Hide checklist'
                                  : `Show ${guidanceChecks.length} checks${suggestions.length ? ` & ${suggestions.length} notes` : ''}`
                              })
                            : null
                        ]
                      }),
                      jsx('p', { className: 'mt-1 text-[11px] leading-relaxed text-(--ui-text-secondary)', children: run.critic_rationale }),
                      showChecks
                        ? jsxs('div', {
                            className: 'mt-2 flex flex-col gap-1',
                            children: [
                              ...guidanceChecks.map((row, idx) =>
                                jsxs(
                                  'div',
                                  {
                                    key: idx,
                                    className: 'flex items-start gap-1.5 text-[11px]',
                                    children: [
                                      jsx(StatusDot, {
                                        className: 'mt-1.5 shrink-0',
                                        tone: row.status === 'pass' ? 'good' : row.status === 'fail' ? 'bad' : 'warn'
                                      }),
                                      jsx('span', { children: `${row.criterion}` })
                                    ]
                                  },
                                  idx
                                )
                              ),
                              suggestions.length
                                ? jsxs('div', {
                                    className: 'mt-1.5 border-t border-(--ui-stroke-tertiary) pt-1.5',
                                    children: [
                                      jsx('div', { className: 'text-[10px] font-semibold uppercase text-(--ui-text-tertiary)', children: 'Non-blocking Critic Notes' }),
                                      ...suggestions.map((s, idx) =>
                                        jsx('div', { key: idx, className: 'text-[11px] text-(--ui-text-tertiary)', children: `• ${s.message}` }, idx)
                                      )
                                    ]
                                  })
                                : null
                            ]
                          })
                        : null
                    ]
                  })
                : null,

              // Collapsible loop history (so process logs never crowd out the deliverable)
              recentLog.length
                ? jsxs('div', {
                    className: 'border-t border-(--ui-stroke-tertiary) pt-1.5',
                    children: [
                      jsx('button', {
                        type: 'button',
                        onClick: () => setShowHistory(v => !v),
                        className: 'text-[11px] text-(--ui-text-tertiary) hover:text-foreground',
                        children: showHistory ? 'Hide loop history' : `Loop history (${recentLog.length} steps)`
                      }),
                      showHistory
                        ? jsx('div', {
                            className: 'mt-1 flex flex-col gap-0.5',
                            children: recentLog.map((ev, i) =>
                              jsx('div', { key: i, className: 'text-[11px] text-(--ui-text-tertiary)', children: `• [${ev.stage}] ${ev.summary}` }, i)
                            )
                          })
                        : null
                    ]
                  })
                : null
            ]
          })
        : null,

      run.status === 'failed'
        ? jsxs('div', {
            className: 'flex flex-wrap items-center gap-1.5',
            children: [
              jsx(Button, {
                size: 'sm',
                disabled: busyAction,
                onClick: () => void doAction('retry'),
                children: `Retry ${failedStageLabel(run)}`
              }),
              jsx(Button, {
                size: 'sm',
                variant: 'outline',
                onClick: () => openRunInMonitor(run.run_id, 'live'),
                children: 'Inspect Details'
              })
            ]
          })
        : run.status === 'ready_for_expert'
        ? jsxs('div', {
            className: 'flex flex-col gap-2 rounded-md border border-(--ui-accent)/40 bg-(--chrome-action-hover)/50 p-2.5',
            children: [
              jsx('div', {
                className: 'text-[11px] text-foreground',
                children: previewFiles.length
                  ? `Step 1: Try ${previewFiles[0]} or inspect the diff. Step 2: Click Ship & Merge to merge into main, or type feedback below to refine.`
                  : 'Step 1: Review the summary and diff. Step 2: Click Ship & Merge to merge into main, or type feedback below to refine.'
              }),
              jsxs('div', {
                className: 'flex flex-wrap items-center gap-1.5',
                children: [
                  ...previewFiles.slice(0, 2).map((pf, idx) =>
                    jsx(
                      Button,
                      {
                        key: idx,
                        size: 'sm',
                        variant: 'secondary',
                        disabled: busyAction,
                        onClick: () => void doAction('open', { file: pf }),
                        children: pf.endsWith('.html') ? `Play / Open ${pf}` : `Open ${pf}`
                      },
                      idx
                    )
                  ),
                  jsx(Button, {
                    size: 'sm',
                    variant: 'outline',
                    onClick: () => openRunInMonitor(run.run_id, 'diff'),
                    children: 'View Diff'
                  }),
                  jsx(Button, {
                    size: 'sm',
                    variant: 'outline',
                    disabled: busyAction,
                    onClick: () => void doAction('open'),
                    children: 'Open Folder'
                  }),
                  jsx(Button, {
                    size: 'sm',
                    disabled: busyAction,
                    onClick: () => void doAction('ship'),
                    children: 'Ship & Merge'
                  })
                ]
              }),
              jsxs('div', {
                className: 'flex items-center gap-1.5',
                children: [
                  jsx(Input, {
                    value: steerText,
                    onChange: e => setSteerText(e.target.value),
                    placeholder: 'Want changes before shipping? Type guidance here…',
                    className: 'h-7 flex-1 text-xs',
                    onKeyDown: e => {
                      if (e.key === 'Enter' && steerText.trim()) {
                        void doAction('steer', { text: steerText.trim() })
                      }
                    }
                  }),
                  jsx(Button, {
                    size: 'sm',
                    variant: 'secondary',
                    disabled: busyAction || !steerText.trim(),
                    onClick: () => void doAction('steer', { text: steerText.trim() }),
                    children: 'Refine'
                  })
                ]
              })
            ]
          })
        : run.status !== 'shipped' && run.status !== 'aborted'
        ? jsxs('div', {
            className: 'flex flex-wrap items-center gap-1.5',
            children: [
              jsx(Input, {
                value: steerText,
                onChange: e => setSteerText(e.target.value),
                placeholder: 'Send mid-flight guidance…',
                className: 'h-7 flex-1 text-xs',
                style: { minWidth: 180 },
                onKeyDown: e => {
                  if (e.key === 'Enter' && steerText.trim()) {
                    void doAction('steer', { text: steerText.trim() })
                  }
                }
              }),
              jsx(Button, {
                size: 'sm',
                variant: 'secondary',
                disabled: busyAction || !steerText.trim(),
                onClick: () => void doAction('steer', { text: steerText.trim() }),
                children: 'Steer'
              }),
              jsx(Button, {
                size: 'sm',
                variant: 'outline',
                onClick: () => openRunInMonitor(run.run_id, 'live'),
                children: 'Open Monitor'
              }),
              isRunning
                ? jsx(Button, { size: 'sm', variant: 'outline', disabled: busyAction, onClick: () => void doAction('abort'), children: 'Stop' })
                : null
            ]
          })
        : jsxs('div', {
            className: 'flex flex-wrap items-center gap-1.5',
            children: [
              ...previewFiles.slice(0, 1).map((pf, idx) =>
                jsx(
                  Button,
                  {
                    key: idx,
                    size: 'sm',
                    variant: 'secondary',
                    disabled: busyAction,
                    onClick: () => void doAction('open', { file: pf }),
                    children: `Open ${pf}`
                  },
                  idx
                )
              ),
              jsx(Button, {
                size: 'sm',
                variant: 'outline',
                onClick: () => openRunInMonitor(run.run_id, 'diff'),
                children: 'View Full Run'
              })
            ]
          })
    ]
  })
}

function EpacMonitorView({ wide = false }) {
  const qc = useQueryClient()
  const { data: runs = [], isLoading } = useEpacRuns()
  const focusedId = useValue($focusedRunId)
  const tab = useValue($focusedTab)
  const setTab = next => $focusedTab.set(next)
  const [showFailed, setShowFailed] = useState(false)
  const [showRunsSidebar, setShowRunsSidebar] = useState(true)
  const [showDiagram, setShowDiagram] = useState(true)
  const [runFilter, setRunFilter] = useState('')
  const [nodeFilter, setNodeFilter] = useState('')
  const [steerText, setSteerText] = useState('')
  const [busyAction, setBusyAction] = useState(false)

  // Always keep the latest run AND the explicitly focused run visible even if failed!
  const latestId = runs[0]?.run_id || ''
  const olderFailedCount = runs.filter(
    r => (r.status === 'failed' || r.status === 'aborted') && r.run_id !== latestId && r.run_id !== focusedId
  ).length
  const statusFiltered = showFailed
    ? runs
    : runs.filter(
        r =>
          (r.status !== 'failed' && r.status !== 'aborted') ||
          r.run_id === latestId ||
          r.run_id === focusedId
      )
  const q = runFilter.trim().toLowerCase()
  const displayRuns = q
    ? statusFiltered.filter(
        r =>
          (r.title || '').toLowerCase().includes(q) ||
          (r.run_id || '').toLowerCase().includes(q) ||
          humanStatusLabel(r.status).toLowerCase().includes(q)
      )
    : statusFiltered.length
    ? statusFiltered
    : runs

  const selected =
    (focusedId ? runs.find(r => r.run_id === focusedId) : null) ||
    displayRuns[0] ||
    null
  const isRunning = Boolean(selected && (selected.status === 'running' || selected.background_running))
  const now = useNowTick(true)

  const { data: detailData } = useQuery({
    queryKey: ['plugin', 'epac', 'run', selected?.run_id || ''],
    enabled: Boolean(selected && (tab === 'diff' || tab === 'plan')),
    queryFn: async () => {
      if (!selected) return null
      const res = await host.request('plugin.epac.run', { run_id: selected.run_id })
      return res?.run || null
    },
    refetchInterval: isRunning ? 3000 : false
  })

  const { data: traceData } = useQuery({
    queryKey: ['plugin', 'epac', 'trace', selected?.run_id || ''],
    enabled: Boolean(selected),
    queryFn: async () => {
      if (!selected) return null
      try {
        const res = await host.request('plugin.epac.trace', { run_id: selected.run_id })
        return res?.trace || null
      } catch {
        return null
      }
    },
    refetchInterval: isRunning ? 1500 : 8000
  })

  useEffect(() => {
    setNodeFilter('')
  }, [selected?.run_id])

  async function runAction(action, extra = {}) {
    if (!selected || busyAction) return
    setBusyAction(true)
    haptic('tap')
    try {
      await host.request('plugin.epac.action', {
        run_id: selected.run_id,
        action,
        ...extra
      })
      if (action === 'steer') setSteerText('')
      await qc.invalidateQueries({ queryKey: RUNS_QUERY_KEY })
      host.notify({ kind: 'info', message: `EPAC: ${action} applied to "${selected.title}"` })
    } catch (err) {
      host.notify({ kind: 'error', message: `EPAC action failed: ${err?.message || err}` })
    } finally {
      setBusyAction(false)
    }
  }

  if (isLoading) {
    return jsxs('div', {
      className: 'flex h-full items-center justify-center gap-2 p-4 text-xs text-(--ui-text-tertiary)',
      children: [jsx(GlyphSpinner, { spinner: 'braille' }), 'Loading EPAC runs…']
    })
  }

  if (!selected) {
    return jsx('div', {
      className: 'flex h-full items-center justify-center p-4',
      children: jsx(EmptyState, {
        title: 'No EPAC runs yet',
        description: 'Ask Hermes to run EPAC on a task in any chat to watch Planner, Actor, and Critic iterate live.'
      })
    })
  }

  const live = selected.live || {}
  const headline = humanHeadline(selected)
  const activityTail = Array.isArray(live.activity_tail) ? [...live.activity_tail].reverse() : []
  const refLog = Array.isArray(selected.refinement_log) ? [...selected.refinement_log].reverse() : []
  const elapsed = isRunning ? formatElapsed(live.stage_started_at_ms, now) : ''

  const runsPanel =
    wide && !showRunsSidebar
      ? null
      : jsxs('div', {
          className: cn(
            'flex flex-col gap-1.5 overflow-hidden',
            wide
              ? 'h-full shrink-0 border-r border-(--ui-stroke-tertiary) pr-2.5'
              : 'shrink-0 rounded-md border border-(--ui-stroke-tertiary) p-2'
          ),
          style: wide ? { width: 215, minWidth: 215, maxWidth: 215, flexShrink: 0 } : { maxHeight: 148 },
          children: [
            jsxs('div', {
              className: 'flex items-center justify-between gap-1.5',
              children: [
                jsx('span', {
                  className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)',
                  children: `Runs (${displayRuns.length})`
                }),
                jsxs('div', {
                  className: 'flex items-center gap-2',
                  children: [
                    olderFailedCount > 0
                      ? jsx('button', {
                          type: 'button',
                          onClick: () => setShowFailed(v => !v),
                          className: 'text-[10px] text-(--ui-text-tertiary) hover:text-foreground',
                          children: showFailed ? 'Hide failed' : `+${olderFailedCount} failed`
                        })
                      : null,
                    wide
                      ? jsx('button', {
                          type: 'button',
                          title: 'Collapse runs list for more reading space',
                          onClick: () => setShowRunsSidebar(false),
                          className: 'text-[11px] text-(--ui-text-tertiary) hover:text-foreground',
                          children: '«'
                        })
                      : null
                  ]
                })
              ]
            }),
      wide
        ? jsx(Input, {
            value: runFilter,
            onChange: e => setRunFilter(e.target.value),
            placeholder: 'Filter runs…',
            className: 'h-7 text-xs'
          })
        : null,
      jsx('div', {
        className: 'flex-1 overflow-y-auto',
        children: jsxs('table', {
          className: 'w-full border-collapse text-left',
          children: [
            jsx('thead', {
              className: 'sticky top-0 bg-background text-[10px] uppercase tracking-wider text-(--ui-text-tertiary)',
              children: jsxs('tr', {
                className: 'border-b border-(--ui-stroke-tertiary)',
                children: [
                  jsx('th', { className: 'py-1 pr-2 font-medium', children: 'Run' }),
                  !wide ? jsx('th', { className: 'py-1 pr-2 font-medium', children: 'Status' }) : null,
                  jsx('th', { className: 'py-1 text-right font-medium', children: 'When' })
                ]
              })
            }),
            jsx('tbody', {
              children: displayRuns.map(r => {
                const isSel = r.run_id === selected.run_id
                const isRunActive = r.status === 'running' || r.background_running
                return jsxs(
                  'tr',
                  {
                    key: r.run_id,
                    title: `${r.title} (#${r.run_id})`,
                    onClick: () => $focusedRunId.set(r.run_id),
                    className: cn(
                      'cursor-pointer border-b border-(--ui-stroke-tertiary)/50 transition-colors',
                      isSel ? 'bg-(--chrome-action-hover) text-foreground' : 'text-(--ui-text-secondary) hover:bg-(--chrome-action-hover)/50 hover:text-foreground'
                    ),
                    children: [
                      jsxs('td', {
                        className: 'max-w-0 py-1.5 pr-2',
                        children: [
                          jsxs('div', {
                            className: 'flex items-center gap-1.5',
                            children: [
                              isRunActive
                                ? jsx(GlyphSpinner, { className: 'shrink-0 text-(--ui-accent)', spinner: 'braille' })
                                : jsx(StatusDot, { className: 'shrink-0', tone: statusTone(r.status) }),
                              jsx('span', { className: cn('truncate text-[11px]', isSel && 'font-semibold'), children: r.title })
                            ]
                          }),
                          wide
                            ? jsx('div', {
                                className: 'mt-0.5 pl-3 text-[10px] text-(--ui-text-tertiary)',
                                children: `${humanStatusLabel(r.status)}${r.files_changed ? ` · ${r.files_changed} files` : ''}`
                              })
                            : null
                        ]
                      }),
                      !wide
                        ? jsx('td', {
                            className: 'whitespace-nowrap py-1.5 pr-2 text-[10px] text-(--ui-text-tertiary)',
                            children: humanStatusLabel(r.status)
                          })
                        : null,
                      jsx('td', {
                        className: 'whitespace-nowrap py-1.5 text-right text-[10px] text-(--ui-text-tertiary)',
                        children: formatAgo(r.updated_at, now)
                      })
                    ]
                  },
                  r.run_id
                )
              })
            })
          ]
        })
      })
    ]
  })

  const detailPanel = jsxs('div', {
    className: 'flex min-w-0 flex-1 flex-col gap-2 overflow-hidden',
    children: [
      // Compact 2-line Status Header (saves vertical space for reading!)
      jsxs('div', {
        className: cn(
          'rounded-lg border px-3 py-2',
          selected.status === 'ready_for_expert' || selected.status === 'awaiting_human'
            ? 'border-(--ui-accent) bg-(--chrome-action-hover)'
            : 'border-(--ui-stroke-tertiary)'
        ),
        children: [
          jsxs('div', {
            className: 'flex items-center justify-between gap-2',
            children: [
              jsxs('div', {
                className: 'flex min-w-0 items-center gap-2',
                children: [
                  wide && !showRunsSidebar
                    ? jsx('button', {
                        type: 'button',
                        onClick: () => setShowRunsSidebar(true),
                        className: 'shrink-0 rounded border border-(--ui-stroke-tertiary) px-1.5 py-0.5 text-[10px] text-(--ui-text-secondary) hover:text-foreground',
                        children: `» Runs (${displayRuns.length})`
                      })
                    : null,
                  isRunning
                    ? jsx(GlyphSpinner, { className: 'shrink-0 text-(--ui-accent)', spinner: 'braille' })
                    : jsx(StatusDot, { className: 'shrink-0', tone: statusTone(selected.status) }),
                  jsx('div', { className: 'truncate text-sm font-semibold', children: selected.title }),
                  jsx('span', { className: 'hidden truncate text-xs text-(--ui-text-secondary) md:inline', children: `· ${headline.title}` })
                ]
              }),
              jsxs('div', {
                className: 'flex shrink-0 items-center gap-2',
                children: [
                  wide
                    ? jsx('button', {
                        type: 'button',
                        onClick: () => setShowDiagram(v => !v),
                        className: 'text-[11px] text-(--ui-text-tertiary) hover:text-foreground',
                        children: showDiagram ? 'Hide flow' : 'Show flow'
                      })
                    : null,
                  elapsed ? jsx('span', { className: 'text-[11px] font-medium text-(--ui-accent)', children: elapsed }) : null,
                  jsx(Badge, { variant: 'outline', children: `${humanStatusLabel(selected.status)} · c${selected.cycle}` })
                ]
              })
            ]
          }),
          jsxs('div', {
            className: 'mt-1 flex flex-wrap items-center gap-3 text-[11px] text-(--ui-text-tertiary)',
            children: [
              selected.worktree_branch ? jsx('span', { children: selected.worktree_branch }) : null,
              selected.files_changed ? jsx('span', { children: `${selected.files_changed} files (+${selected.lines_added}/-${selected.lines_removed})` }) : null,
              selected.tokens?.total ? jsx('span', { children: `${selected.tokens.total.toLocaleString()} tokens` }) : null,
              jsx('span', { children: `#${selected.run_id}` })
            ]
          })
        ]
      }),

      // Live BPMN / BPEL Process Diagram (compact 132px & collapsible) or 4-stage strip
      wide
        ? showDiagram && traceData?.diagram
          ? jsx(EpacBpmnDiagram, {
              diagram: traceData.diagram,
              selectedNode: nodeFilter,
              onSelectNode: next => {
                setNodeFilter(next)
                if (next) setTab('trace')
              }
            })
          : null
        : jsx(StageStrip, { run: selected, isRunning, compact: true }),

      // Tabs
      jsxs('div', {
        className: 'flex items-center gap-1 border-b border-(--ui-stroke-tertiary) pb-1.5',
        children: [
          ['trace', `Trace & Logs (${traceData?.spans?.length || 0})`],
          ['live', 'Overview'],
          ['plan', 'Plan'],
          ['diff', `Changes (${selected.files_changed || 0})`]
        ].map(([k, lbl]) =>
          jsx(
            'button',
            {
              key: k,
              type: 'button',
              onClick: () => setTab(k),
              className: cn(
                'rounded px-2.5 py-1 text-xs transition-colors',
                tab === k
                  ? 'bg-(--chrome-action-hover) font-medium text-foreground'
                  : 'text-(--ui-text-tertiary) hover:text-foreground'
              ),
              children: lbl
            },
            k
          )
        )
      }),

      // Main scrollable body (ZERO raw JSON!)
      jsx('div', {
        className: cn('flex-1 pr-1', tab === 'trace' ? 'overflow-hidden' : 'overflow-y-auto'),
        children:
          tab === 'trace'
            ? jsx(TraceExplorer, {
                trace: traceData,
                nodeFilter,
                onClearFilter: () => setNodeFilter(''),
                onOpenFile: rel => void runAction('open', { file: rel }),
                wide
              })
            : tab === 'diff'
            ? jsx(ColorDiff, { diffText: detailData?.diff })
            : tab === 'plan'
            ? jsx(PlanCards, { plan: detailData?.plan })
            : jsxs('div', {
                className: 'flex flex-col gap-3.5 pb-2',
                children: [
                  traceData?.task_progress?.length ? jsx(TaskProgressList, { tasks: traceData.task_progress }) : null,
                  selected.output_summary || selected.preview_files?.length
                    ? jsxs('div', {
                        className: 'rounded-md border border-(--ui-stroke-tertiary) p-3',
                        children: [
                          jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'What Was Built' }),
                          selected.output_summary
                            ? jsx('p', { className: 'mt-1 text-xs leading-relaxed text-foreground', children: selected.output_summary })
                            : null,
                          jsxs('div', {
                            className: 'mt-2 flex flex-wrap items-center gap-1.5',
                            children: [
                              ...(selected.preview_files || []).map((pf, idx) =>
                                jsx(
                                  Button,
                                  {
                                    key: idx,
                                    size: 'sm',
                                    variant: 'secondary',
                                    disabled: busyAction,
                                    onClick: () => void runAction('open', { file: pf }),
                                    children: pf.endsWith('.html') ? `Play / Open ${pf}` : `Open ${pf}`
                                  },
                                  idx
                                )
                              ),
                              jsx(Button, {
                                size: 'sm',
                                variant: 'outline',
                                disabled: busyAction,
                                onClick: () => void runAction('open'),
                                children: 'Open Folder'
                              }),
                              ...(selected.files || []).map((f, idx) =>
                                jsx(
                                  Badge,
                                  {
                                    key: `f-${idx}`,
                                    variant: 'outline',
                                    children: `${f.action === 'created' ? '+' : 'M'} ${f.path} (+${f.lines_added})`
                                  },
                                  `f-${idx}`
                                )
                              )
                            ]
                          })
                        ]
                      })
                    : null,

                  selected.critic_rationale
                    ? jsxs('div', {
                        className: 'rounded-md border border-(--ui-stroke-tertiary) p-3',
                        children: [
                          jsx('div', {
                            className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)',
                            children: `Critic Review (${shortModel(selected.stages?.critic)})`
                          }),
                          jsx('p', { className: 'mt-1 text-xs leading-relaxed text-(--ui-text-secondary)', children: selected.critic_rationale })
                        ]
                      })
                    : null,

                  selected.guidance_checks?.length
                    ? jsxs('div', {
                        className: 'flex flex-col gap-1.5',
                        children: [
                          jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Critic Guidance Scorecard' }),
                          ...selected.guidance_checks.map((row, idx) =>
                            jsxs(
                              'div',
                              {
                                key: idx,
                                className: 'flex items-start gap-2 rounded-md border border-(--ui-stroke-tertiary) px-2.5 py-1.5 text-xs',
                                children: [
                                  jsx(StatusDot, {
                                    className: 'mt-1.5 shrink-0',
                                    tone: row.status === 'pass' ? 'good' : row.status === 'fail' ? 'bad' : 'warn'
                                  }),
                                  jsxs('div', {
                                    children: [
                                      jsx('div', { className: 'font-medium text-foreground', children: row.criterion }),
                                      row.evidence
                                        ? jsx('div', { className: 'text-[11px] text-(--ui-text-tertiary)', children: row.evidence })
                                        : null
                                    ]
                                  })
                                ]
                              },
                              idx
                            )
                          )
                        ]
                      })
                    : null,

                  jsxs('div', {
                    className: 'flex flex-col gap-1.5',
                    children: [
                      jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Refinement Timeline (What EPAC Did)' }),
                      ...refLog.slice(0, 15).map((ev, idx) =>
                        jsxs(
                          'div',
                          {
                            key: idx,
                            className: 'flex items-baseline gap-2 text-xs text-(--ui-text-secondary)',
                            children: [
                              jsx('span', { className: 'shrink-0 rounded border border-(--ui-stroke-tertiary) px-1.5 py-0.5 text-[10px] uppercase text-(--ui-text-tertiary)', children: ev.stage }),
                              jsx('span', { children: ev.summary })
                            ]
                          },
                          idx
                        )
                      )
                    ]
                  }),

                  activityTail.length
                    ? jsxs('div', {
                        className: 'flex flex-col gap-1',
                        children: [
                          jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Live Worker Tool Activity' }),
                          jsx('div', {
                            className: 'rounded-md border border-(--ui-stroke-tertiary) p-2 font-mono text-[11px]',
                            children: activityTail.slice(0, 15).map((ev, idx) =>
                              jsxs(
                                'div',
                                {
                                  key: idx,
                                  className: 'flex items-baseline gap-1.5 py-0.5 text-(--ui-text-secondary)',
                                  children: [
                                    jsx('span', { className: 'shrink-0 text-[10px] text-(--ui-text-tertiary)', children: `[${ev.stage}]` }),
                                    jsx('span', { className: 'truncate', children: ev.text })
                                  ]
                                },
                                idx
                              )
                            )
                          })
                        ]
                      })
                    : null
                ]
              })
      }),

      // Footer controls
      jsxs('div', {
        className: 'flex flex-col gap-2 border-t border-(--ui-stroke-tertiary) pt-2.5',
        children: [
          jsxs('div', {
            className: 'flex gap-1.5',
            children: [
              jsx(Input, {
                value: steerText,
                onChange: e => setSteerText(e.target.value),
                placeholder: 'Give follow-up guidance (runs another refinement cycle)…',
                className: 'h-8 flex-1 text-xs',
                onKeyDown: e => {
                  if (e.key === 'Enter' && steerText.trim()) {
                    void runAction('steer', { text: steerText.trim() })
                  }
                }
              }),
              jsx(Button, {
                size: 'sm',
                variant: 'secondary',
                disabled: busyAction || !steerText.trim(),
                onClick: () => void runAction('steer', { text: steerText.trim() }),
                children: 'Send Guidance'
              })
            ]
          }),
          jsxs('div', {
            className: 'flex flex-wrap items-center gap-2',
            children: [
              selected.status === 'failed' || selected.status === 'aborted'
                ? jsx(Button, {
                    size: 'sm',
                    disabled: busyAction,
                    onClick: () => void runAction('retry'),
                    children: `Retry ${failedStageLabel(selected)}`
                  })
                : null,
              selected.status === 'ready_for_expert'
                ? jsx(Button, { size: 'sm', disabled: busyAction, onClick: () => void runAction('ship'), children: 'Ship & Merge' })
                : null,
              selected.status === 'awaiting_human' && selected.human_wait?.stage === 'actor'
                ? jsx(Button, { size: 'sm', disabled: busyAction, onClick: () => void runAction('done'), children: 'Ready for Critic' })
                : null,
              isRunning
                ? jsx(Button, { size: 'sm', variant: 'outline', disabled: busyAction, onClick: () => void runAction('abort'), children: 'Stop Run' })
                : null
            ]
          })
        ]
      })
    ]
  })

  return jsxs('div', {
    className: cn(
      'flex h-full overflow-hidden text-xs text-foreground',
      wide ? 'flex-row gap-4 p-4' : 'flex-col gap-2.5 p-3'
    ),
    children: [runsPanel, detailPanel]
  })
}

export default {
  id: ID,
  name: 'EPAC Live Monitor',
  register(ctx) {
    ctx.register({
      id: 'route',
      area: ROUTES_AREA,
      data: { path: '/epac' },
      render: () => jsx(EpacMonitorView, { wide: true })
    })

    ctx.register({
      id: 'sidebar-nav',
      area: SIDEBAR_NAV_AREA,
      order: 60,
      data: { path: '/epac', label: 'EPAC', codicon: 'sync' }
    })

    ctx.register({
      id: 'directive',
      area: TRANSCRIPT_DIRECTIVE_AREA,
      data: {
        name: 'epac',
        render: ({ attrs }) => jsx(InlineEpacDirective, { attrs })
      }
    })

    ctx.register({
      id: 'pane',
      area: 'panes',
      title: 'EPAC',
      data: { placement: 'right', width: '360px' },
      render: () => jsx(EpacMonitorView, { wide: false })
    })

    ctx.register({
      id: 'chip',
      area: 'statusBar.right',
      order: 120,
      render: () => jsx(EpacChip, {})
    })

    ctx.register({
      id: 'open-palette',
      area: PALETTE_AREA,
      data: {
        label: 'EPAC: Open Live Monitor',
        run: () => host.navigate('/epac')
      }
    })
  }
}
