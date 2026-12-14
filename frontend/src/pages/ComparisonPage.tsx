import { useEffect, useState } from 'react';
import { isAxiosError } from 'axios';
import { Cpu, Zap } from 'lucide-react';
import { ImageDropzone } from '../components/ImageDropzone';
import { compareModels } from '../services/api';
import type { ComparisonResponse, ModelBenchmarkResult, ModelType } from '../types';

const models: { key: ModelType; label: string }[] = [
  { key: 'yolov8n', label: 'YOLOv8n' },
  { key: 'yolov8s', label: 'YOLOv8s' },
  { key: 'yolov5', label: 'YOLOv5' },
];
const imageSizes = [640, 800, 960];
const personThresholds = [0.15, 0.20, 0.25, 0.30, 0.35];
const metrics: { label: string; value: (result: ModelBenchmarkResult) => string | number }[] = [
  { label: 'Inference time', value: (result) => result.inference_time_ms + ' ms' },
  { label: 'Person detections', value: ({ summary }) => summary.detected_people },
  { label: 'Helmet detections', value: ({ summary }) => summary.detected_helmets },
  { label: 'Workers inferred from vests', value: ({ summary }) => summary.inferred_workers },
  { label: 'Workers with enough evidence', value: ({ summary }) => summary.valid_evaluated },
  { label: 'Workers with a matched helmet', value: ({ summary }) => summary.helmet_ok },
  { label: 'Workers flagged for no helmet', value: ({ summary }) => summary.danger_no_helmet },
  { label: 'Workers with insufficient evidence', value: ({ summary }) => summary.insufficient_evidence },
  {
    label: 'Helmet compliance among evaluated workers',
    value: ({ summary }) => summary.valid_evaluated > 0
      ? summary.helmet_compliance_rate.toFixed(1) + '%'
      : 'Insufficient evidence',
  },
];

export const ComparisonPage = () => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [imageSize, setImageSize] = useState(800);
  const [personThreshold, setPersonThreshold] = useState(0.35);
  const [isLoading, setIsLoading] = useState(false);
  const [comparison, setComparison] = useState<ComparisonResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (previewUrl) return () => URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  const selectFile = (file: File | null) => {
    if (isLoading) return;
    setSelectedFile(file);
    setPreviewUrl(file ? URL.createObjectURL(file) : null);
    setComparison(null);
    setError(null);
  };

  const runComparison = async () => {
    if (!selectedFile || isLoading) return;
    setIsLoading(true);
    setComparison(null);
    setError(null);

    try {
      setComparison(await compareModels(selectedFile, 0.25, personThreshold, 0.45, imageSize));
    } catch (failure) {
      const detail = isAxiosError<{ detail?: unknown }>(failure) ? failure.response?.data.detail : undefined;
      setError(typeof detail === 'string' ? detail : 'Could not run the comparison. Try again.');
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="flex flex-col gap-6">
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="flex items-center gap-2 text-base font-bold text-slate-900">
          <Cpu className="h-5 w-5 text-teal-600" />
          Compare PPE models
        </h2>
        <p className="mt-1 text-sm text-slate-600">Run YOLOv8n, YOLOv8s, and YOLOv5 on the same image and settings.</p>

        <div className="mt-4 grid items-center gap-5 md:grid-cols-[2fr_1fr]">
          <ImageDropzone
            selectedFile={selectedFile}
            previewUrl={previewUrl}
            onFileSelect={selectFile}
            onClear={() => selectFile(null)}
            accentColor="teal"
            label="Select an image to compare"
          />
          <div className="grid grid-cols-2 gap-3">
            <label className="text-xs font-semibold text-slate-700">
              Inference size
              <select
                className="mt-1 block w-full rounded-lg border border-slate-300 bg-white p-2 text-sm"
                disabled={isLoading}
                value={imageSize}
                onChange={(event) => setImageSize(Number(event.target.value))}
              >
                {imageSizes.map((size) => <option key={size} value={size}>{size} px</option>)}
              </select>
            </label>
            <label className="text-xs font-semibold text-slate-700">
              Person confidence
              <select
                className="mt-1 block w-full rounded-lg border border-slate-300 bg-white p-2 text-sm"
                disabled={isLoading}
                value={personThreshold}
                onChange={(event) => setPersonThreshold(Number(event.target.value))}
              >
                {personThresholds.map((threshold) => <option key={threshold} value={threshold}>{threshold.toFixed(2)}</option>)}
              </select>
            </label>
            <p className="col-span-2 text-xs text-slate-500">PPE confidence 0.25 · NMS IoU 0.45</p>
            <button
              type="button"
              onClick={runComparison}
              disabled={!selectedFile || isLoading}
              className="col-span-2 flex items-center justify-center gap-2 rounded-xl bg-teal-700 p-3 text-sm font-bold text-white hover:bg-teal-800 disabled:bg-slate-400"
            >
              {isLoading ? (
                <span className="h-4 w-4 animate-spin rounded-full border-2 border-white border-t-transparent" />
              ) : (
                <Zap className="h-4 w-4" />
              )}
              {isLoading ? 'Running models…' : 'Compare models'}
            </button>
          </div>
        </div>
        {error && <p role="alert" className="mt-4 text-sm text-rose-700">{error}</p>}
      </section>

      {comparison && (
        <>
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <h3 className="text-sm font-bold text-slate-900">Results for this image</h3>
            <p className="mt-1 text-xs text-slate-500">
              {comparison.settings.imgsz} px · Person {comparison.settings.conf_person.toFixed(2)}
              {' · PPE '}{comparison.settings.conf_ppe.toFixed(2)}
              {' · NMS IoU '}{comparison.settings.iou_threshold.toFixed(2)}
            </p>
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-700">
                  <tr>
                    <th scope="col" className="p-3">Metric</th>
                    {models.map(({ key, label }) => <th scope="col" className="p-3" key={key}>{label}</th>)}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {metrics.map(({ label, value }) => (
                    <tr key={label}>
                      <th scope="row" className="p-3 font-medium text-slate-700">{label}</th>
                      {models.map(({ key }) => {
                        const result = comparison.results[key];
                        return <td className="p-3 tabular-nums" key={key}>{result ? value(result) : '—'}</td>;
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <div className="grid gap-5 lg:grid-cols-3">
            {models.map(({ key, label }) => {
              const result = comparison.results[key];
              return (
                <section className="min-w-0 rounded-xl border border-slate-200 bg-white p-4 shadow-sm" key={key}>
                  <h3 className="text-sm font-bold text-slate-900">{label}</h3>
                  {result ? (
                    <>
                      <p className="mt-1 break-all font-mono text-xs text-slate-600">{result.checkpoint}</p>
                      <img
                        src={result.image_base64}
                        alt={label + ' detections and worker assessments'}
                        className="mt-3 max-h-80 w-full rounded-lg border border-slate-200 object-contain"
                      />
                    </>
                  ) : (
                    <p className="mt-2 text-sm text-rose-700">{comparison.errors[key] ?? 'Result unavailable.'}</p>
                  )}
                </section>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
};
