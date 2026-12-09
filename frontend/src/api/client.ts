import type {
  HealthResponse,
  IndexScope,
  SampleIndicesResponse,
  SampleMetadataResponse,
  SampleSegmentationResponse,
  SamplesListResponse,
  SampleVisualizationsResponse,
  SpectrumRequestPayload,
  SpectrumResponse,
  UavFlightAnalysisResponse,
  UavFlightsListResponse,
  UavRegionResponse,
  ExperimentalStatusResponse,
  PotatoPredictResponse,
} from "../types/api";

const EXPLICIT_API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

function getFallbackBackendOrigin(): string | null {
  if (EXPLICIT_API_BASE) return null;
  if (typeof window === "undefined") return null;
  const host = window.location.hostname;
  if ((host === "127.0.0.1" || host === "localhost") && window.location.port !== "8000") {
    return `${window.location.protocol}//${host}:8000`;
  }
  return null;
}

async function parseErrorDetail(response: Response): Promise<{ detail: string; isJsonDetail: boolean }> {
  let detail = `Request failed (${response.status})`;
  let isJsonDetail = false;
  try {
    const errBody = await response.json();
    if (typeof errBody?.detail === "string") {
      detail = errBody.detail;
      isJsonDetail = true;
    } else if (Array.isArray(errBody?.detail) && errBody.detail[0]?.msg) {
      detail = String(errBody.detail[0].msg);
      isJsonDetail = true;
    }
  } catch {
    // Non-JSON body
  }
  return { detail, isJsonDetail };
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = {
    "Content-Type": "application/json",
    ...(init?.headers ?? {}),
  };

  let primaryResponse: Response | null = null;
  try {
    primaryResponse = await fetch(`${EXPLICIT_API_BASE}${path}`, { ...init, headers });
  } catch {
    primaryResponse = null;
  }

  if (primaryResponse && primaryResponse.ok) {
    return (await primaryResponse.json()) as T;
  }

  const parsed = primaryResponse ? await parseErrorDetail(primaryResponse) : null;
  const fallbackOrigin = getFallbackBackendOrigin();

  if (fallbackOrigin && (!primaryResponse || (!parsed?.isJsonDetail && primaryResponse.status >= 500))) {
    try {
      const directResponse = await fetch(`${fallbackOrigin}${path}`, { ...init, headers });
      if (directResponse.ok) {
        return (await directResponse.json()) as T;
      }
      const directErr = await parseErrorDetail(directResponse);
      throw new Error(directErr.detail);
    } catch (err) {
      if (err instanceof Error && err.message !== "Failed to fetch") {
        throw err;
      }
    }
  }

  if (parsed) {
    throw new Error(parsed.detail);
  }
  throw new Error("Cannot reach FastAPI backend on http://127.0.0.1:8000.");
}

export const apiClient = {
  getHealth(): Promise<HealthResponse> {
    return requestJson<HealthResponse>("/api/health");
  },

  getSamples(): Promise<SamplesListResponse> {
    return requestJson<SamplesListResponse>("/api/samples");
  },

  getSampleMetadata(sampleId: string): Promise<SampleMetadataResponse> {
    return requestJson<SampleMetadataResponse>(`/api/samples/${encodeURIComponent(sampleId)}/metadata`);
  },

  getSampleVisualizations(sampleId: string, toleranceNm = 20): Promise<SampleVisualizationsResponse> {
    return requestJson<SampleVisualizationsResponse>(
      `/api/samples/${encodeURIComponent(sampleId)}/visualizations?tolerance_nm=${encodeURIComponent(toleranceNm)}`,
    );
  },

  getSampleIndices(
    sampleId: string,
    scope: IndexScope = "inclusive_leaf",
    toleranceNm = 20,
    saviL = 0.5,
  ): Promise<SampleIndicesResponse> {
    return requestJson<SampleIndicesResponse>(
      `/api/samples/${encodeURIComponent(sampleId)}/indices?scope=${encodeURIComponent(scope)}&tolerance_nm=${encodeURIComponent(toleranceNm)}&savi_l=${encodeURIComponent(saviL)}`,
    );
  },

  getSampleSegmentation(sampleId: string, toleranceNm = 20): Promise<SampleSegmentationResponse> {
    return requestJson<SampleSegmentationResponse>(
      `/api/samples/${encodeURIComponent(sampleId)}/segmentation?tolerance_nm=${encodeURIComponent(toleranceNm)}`,
    );
  },

  extractSpectrum(sampleId: string, payload: SpectrumRequestPayload): Promise<SpectrumResponse> {
    return requestJson<SpectrumResponse>(`/api/samples/${encodeURIComponent(sampleId)}/spectrum`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  // UAV Field Monitoring endpoints
  getUavFlights(): Promise<UavFlightsListResponse> {
    return requestJson<UavFlightsListResponse>("/api/uav/flights");
  },

  getUavFlightAnalysis(flightId: string, toleranceNm = 20): Promise<UavFlightAnalysisResponse> {
    return requestJson<UavFlightAnalysisResponse>(
      `/api/uav/flights/${encodeURIComponent(flightId)}/analysis?tolerance_nm=${encodeURIComponent(toleranceNm)}`,
    );
  },

  extractUavRegion(flightId: string, payload: SpectrumRequestPayload): Promise<UavRegionResponse> {
    return requestJson<UavRegionResponse>(`/api/uav/flights/${encodeURIComponent(flightId)}/region`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  getExperimentalStatus(): Promise<ExperimentalStatusResponse> {
    return requestJson<ExperimentalStatusResponse>("/api/experimental/status");
  },

  predictPotatoTile(payload: {
    tile_id: string;
    fold?: string;
    model_choice: "primary_mlp" | "baseline_rf";
  }): Promise<PotatoPredictResponse> {
    return requestJson<PotatoPredictResponse>("/api/experimental/potato/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },
};
