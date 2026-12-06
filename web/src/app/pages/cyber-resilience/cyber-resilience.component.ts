import { Component, OnInit, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { RouterLink } from '@angular/router';
import { ApiService, JobInfo, ResilienceReportResponse } from '../../core/api.service';

@Component({
  selector: 'app-cyber-resilience',
  standalone: true,
  imports: [CommonModule, FormsModule, RouterLink],
  templateUrl: './cyber-resilience.component.html',
  styleUrl: './cyber-resilience.component.css',
})
export class CyberResilienceComponent implements OnInit {
  private readonly api = inject(ApiService);

  runId = 'latest';
  loading = signal(false);
  error = signal<string | null>(null);
  report = signal<Record<string, unknown> | null>(null);
  job = signal<JobInfo | null>(null);

  ngOnInit(): void {
    this.refresh();
  }

  refresh(): void {
    this.loading.set(true);
    this.error.set(null);
    this.api.getResilience(this.runId || 'latest').subscribe({
      next: (res: ResilienceReportResponse) => {
        this.loading.set(false);
        if (!res.present) {
          this.report.set(null);
          this.error.set(res.reason || 'No resilience report yet — run an audit.');
          return;
        }
        this.report.set((res.report || {}) as Record<string, unknown>);
      },
      error: (e) => {
        this.loading.set(false);
        this.error.set(this.fmtErr(e));
      },
    });
  }

  startAudit(): void {
    this.loading.set(true);
    this.error.set(null);
    this.api.startResilienceJob({ run_id: this.runId || null, n_repeats: 2 }).subscribe({
      next: (j) => {
        this.job.set(j);
        this.loading.set(false);
        setTimeout(() => this.refresh(), 1500);
      },
      error: (e) => {
        this.loading.set(false);
        this.error.set(this.fmtErr(e));
      },
    });
  }

  get evasionCurve(): { epsilon: number; roc_auc: number | null; clinical_flip_rate: number }[] {
    const r = this.report();
    const evasion = (r?.['evasion'] || {}) as { curve?: unknown[] };
    return (evasion.curve || []) as {
      epsilon: number;
      roc_auc: number | null;
      clinical_flip_rate: number;
    }[];
  }

  get poisonRows(): Record<string, unknown>[] {
    const r = this.report();
    const poison = (r?.['poisoning'] || {}) as { label_flip?: Record<string, unknown>[] };
    return poison.label_flip || [];
  }

  get xai(): Record<string, unknown> | null {
    const r = this.report();
    const x = r?.['xai_stability'];
    return x && typeof x === 'object' ? (x as Record<string, unknown>) : null;
  }

  versionOf(rep: Record<string, unknown>): string {
    return String(rep['cyber_resilience_version'] ?? '?');
  }

  hashPreview(rep: Record<string, unknown>): string {
    const h = String(rep['artifact_sha256'] || 'n/a');
    return h.length > 16 ? `${h.slice(0, 16)}…` : h;
  }

  trackPoison(index: number, row: Record<string, unknown>): string {
    return String(row['rate'] ?? index);
  }

  xaiField(x: Record<string, unknown>, key: string): string {
    const v = x[key] ?? x['error'] ?? '—';
    return String(v);
  }

  xaiJson(x: Record<string, unknown>, key: string): string {
    try {
      return JSON.stringify(x[key] || []);
    } catch {
      return '—';
    }
  }

  private fmtErr(e: unknown): string {
    const err = e as { error?: { detail?: string }; message?: string };
    return err?.error?.detail || err?.message || 'Request failed';
  }
}
