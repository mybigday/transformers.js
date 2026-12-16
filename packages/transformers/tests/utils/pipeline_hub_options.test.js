import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { env, pipeline, AutoTokenizer, ModelRegistry, ModelFileNotFoundError } from "../../src/transformers.js";
import { init } from "../init.js";

init();

// `pipeline()` used to plan its files (config.json, tokenizer/processor probes) and read the
// progress metadata without `cache_dir`, `local_files_only` and `revision`, so those steps
// went to the Hub even when the model itself was loaded from a local cache.

const ENV_KEYS = ["fetch", "useFSCache", "useBrowserCache", "allowLocalModels", "allowRemoteModels", "cacheDir"];

/** Run `fn` with `env` changed, restoring it afterwards. */
async function withEnv(changes, fn) {
  const original = Object.fromEntries(ENV_KEYS.map((key) => [key, env[key]]));
  Object.assign(env, changes);
  try {
    return await fn();
  } finally {
    Object.assign(env, original);
  }
}

describe("Hub options in pipeline file planning (mocked Hub)", () => {
  // Files of the fake model repositories used below. Every other file is a 404.
  const FILES = {
    "config.json": { model_type: "bert", architectures: ["BertForSequenceClassification"] },
    "tokenizer_config.json": { tokenizer_class: "BertTokenizer" },
  };

  /** @type {string[]} The revision of each request made. */
  let revisions;

  const fakeHub = {
    useFSCache: false,
    useBrowserCache: false,
    allowLocalModels: false,
    fetch: async (url) => {
      const [revision, ...file] = String(url).split("/resolve/")[1].split("/");
      revisions.push(revision);
      const content = FILES[file.join("/")];
      if (!content) return new Response("Not Found", { status: 404 });
      const body = JSON.stringify(content);
      return new Response(body, {
        status: 200,
        headers: { "content-type": "application/json", "content-length": String(body.length) },
      });
    },
  };

  beforeEach(() => {
    revisions = [];
  });

  it("pipeline() only requests the given revision", async () => {
    await withEnv(fakeHub, async () => {
      // The fake repository has no model file, so loading fails after the files have been planned.
      await expect(pipeline("text-classification", "test/pipeline-revision", { revision: "abc123", progress_callback: () => {} })).rejects.toThrow();
    });
    expect(revisions.length).toBeGreaterThan(0);
    expect(new Set(revisions)).toEqual(new Set(["abc123"]));
  });

  it("pipeline() makes no requests with local_files_only", async () => {
    // Local models stay enabled: `local_files_only` requires them.
    await withEnv({ ...fakeHub, allowLocalModels: true }, async () => {
      await expect(pipeline("text-classification", "test/pipeline-local", { local_files_only: true, progress_callback: () => {} })).rejects.toThrow(ModelFileNotFoundError);
    });
    expect(revisions).toEqual([]);
  });

  it("AutoTokenizer.from_pretrained() only requests the given revision", async () => {
    await withEnv(fakeHub, async () => {
      // The fake repository has no tokenizer.json.
      await expect(AutoTokenizer.from_pretrained("test/tokenizer-revision", { revision: "abc123" })).rejects.toThrow();
    });
    expect(revisions.length).toBeGreaterThan(0);
    expect(new Set(revisions)).toEqual(new Set(["abc123"]));
  });

  it("AutoTokenizer.from_pretrained() reports a missing tokenizer clearly", async () => {
    await withEnv(fakeHub, async () => {
      await expect(AutoTokenizer.from_pretrained("test/tokenizer-missing", { subfolder: "tokenizer" })).rejects.toThrow(/Tokenizer files are unavailable for "test\/tokenizer-missing": tokenizer\/tokenizer_config\.json was not found/);
    });
  });

  it("ModelRegistry file listings only request the given revision", async () => {
    const options = { revision: "abc123" };
    const expected = ["config.json", "onnx/model.onnx", "tokenizer.json", "tokenizer_config.json"];
    await withEnv(fakeHub, async () => {
      expect(await ModelRegistry.get_files("test/files-revision", options)).toEqual(expected);
      expect(await ModelRegistry.get_pipeline_files("text-classification", "test/pipeline-files-revision", options)).toEqual(expected);
      expect(await ModelRegistry.get_tokenizer_files("test/tokenizer-files-revision", options)).toEqual(["tokenizer.json", "tokenizer_config.json"]);
      expect(await ModelRegistry.get_processor_files("test/processor-files-revision", options)).toEqual([]);
    });
    expect(new Set(revisions)).toEqual(new Set(["abc123"]));
  });

  it("uses the main revision by default", async () => {
    await withEnv(fakeHub, () => ModelRegistry.get_files("test/files-default"));
    expect(new Set(revisions)).toEqual(new Set(["main"]));
  });
});

describe("pipeline() from a pre-populated cache_dir", () => {
  const MODEL_ID = "hf-internal-testing/tiny-random-BertForSequenceClassification";
  const TASK = "text-classification";
  const OPTIONS = { dtype: "fp32" };

  /** @type {string} */
  let root;
  /** @type {string} A cache directory holding every file of the model. */
  let cache_dir;
  /** @type {string[]} */
  let requests;
  /** @type {Object} `env` for every load: the default cache is empty, so only `cache_dir` can serve the files. */
  let cacheEnv;

  const recordingFetch = (realFetch) => (url, init) => {
    requests.push(String(url));
    return realFetch(url, init);
  };
  const blockedFetch = async (url) => {
    requests.push(String(url));
    throw new Error(`Network access is blocked in this test: ${url}`);
  };

  /** Copy the populated cache, without the given file of the model. */
  function cacheWithout(file) {
    const dir = fs.mkdtempSync(path.join(root, "partial-"));
    fs.cpSync(cache_dir, dir, { recursive: true });
    fs.rmSync(path.join(dir, MODEL_ID, file));
    return dir;
  }

  beforeAll(async () => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), "tfjs-cache-dir-"));
    cache_dir = path.join(root, "full");
    requests = [];
    cacheEnv = { useFSCache: true, cacheDir: fs.mkdtempSync(path.join(root, "default-")) };

    // Populate `cache_dir` from the Hub. The local model path is disabled so the files
    // can only come from the Hub, and the download has to land in `cache_dir`.
    const realFetch = env.fetch;
    await withEnv({ ...cacheEnv, allowLocalModels: false, fetch: recordingFetch(realFetch) }, async () => {
      const classifier = await pipeline(TASK, MODEL_ID, { ...OPTIONS, cache_dir });
      await classifier.dispose();
    });
    expect(requests.length).toBeGreaterThan(0);
    for (const file of ["config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model.onnx"]) {
      expect(fs.existsSync(path.join(cache_dir, MODEL_ID, file))).toBe(true);
    }
    expect(fs.readdirSync(cacheEnv.cacheDir)).toEqual([]);
  }, 120_000);

  afterAll(() => {
    fs.rmSync(root, { recursive: true, force: true });
  });

  beforeEach(() => {
    requests = [];
  });

  it("loads with local_files_only and makes no requests", async () => {
    await withEnv({ ...cacheEnv, fetch: blockedFetch }, async () => {
      const progress = [];
      const classifier = await pipeline(TASK, MODEL_ID, { ...OPTIONS, cache_dir, local_files_only: true, progress_callback: (x) => progress.push(x) });
      const output = await classifier("I love transformers!");
      expect(output).toEqual([expect.objectContaining({ label: expect.any(String), score: expect.any(Number) })]);
      expect(progress.at(-1)).toMatchObject({ status: "ready" });
      await classifier.dispose();
    });
    expect(requests).toEqual([]);
  });

  it("reports a missing tokenizer_config.json and makes no requests", async () => {
    const dir = cacheWithout("tokenizer_config.json");
    await withEnv({ ...cacheEnv, fetch: blockedFetch }, async () => {
      const result = pipeline(TASK, MODEL_ID, { ...OPTIONS, cache_dir: dir, local_files_only: true });
      await expect(result).rejects.toThrow(ModelFileNotFoundError);
      await expect(result).rejects.toThrow(/Tokenizer files are unavailable .* requires a tokenizer \(tokenizer_config\.json was not found locally or in the cache\)/);
    });
    expect(requests).toEqual([]);
  });

  it("reports a missing model.onnx and makes no requests", async () => {
    const dir = cacheWithout("onnx/model.onnx");
    await withEnv({ ...cacheEnv, fetch: blockedFetch }, async () => {
      const result = pipeline(TASK, MODEL_ID, { ...OPTIONS, cache_dir: dir, local_files_only: true });
      await expect(result).rejects.toThrow(ModelFileNotFoundError);
      await expect(result).rejects.toThrow(`or in the cache at "${path.join(dir, MODEL_ID, "onnx/model.onnx")}"`);
    });
    expect(requests).toEqual([]);
  });
});
