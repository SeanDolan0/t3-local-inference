import path from "node:path";
import type { Document } from "yaml";
import type { T3LocalConfig } from "../config.ts";
import { parseConfigYaml, resolveConfigPath } from "../config.ts";
import {
  addProfile,
  buildFreshConfig,
  buildProfileCandidate,
  isProfilePresent,
  readConfigDocument,
  resolveModelsDir,
  writeConfig,
} from "./config.ts";
import { findModels } from "./finder.ts";
import type { DiscoveredModel, ScanOptions, ScanResult } from "./types.ts";

/**
 * Scans `modelsDir` for local EXL3 and GGUF models and scaffolds missing
 * Launch Profiles into the master YAML config without modifying existing ones.
 */
export async function scanModels(options: ScanOptions = {}): Promise<ScanResult> {
  const configPath = options.configPath
    ? path.resolve(options.configPath)
    : resolveConfigPath();

  let existing: T3LocalConfig | undefined;
  let doc: Document | null = null;

  const docResult = await readConfigDocument(configPath).catch(() => null);
  if (docResult) {
    doc = docResult.doc;
    try {
      existing = parseConfigYaml(docResult.raw);
    } catch {
      // Existing file may be empty or incomplete; keep doc for non-destructive merge.
    }
  }

  const modelsDir = resolveModelsDir(options.modelsDir, existing);
  const discovered = await findModels(modelsDir, {
    maxDepth: options.maxDepth,
  });

  options.log?.(
    `t3-local scan: discovered ${discovered.length} model(s) in ${modelsDir}`,
  );

  const added: DiscoveredModel[] = [];
  const skipped: ScanResult["skipped"] = [];

  for (const model of discovered) {
    const candidate = buildProfileCandidate(model);

    if (doc && isProfilePresent(doc, candidate)) {
      options.log?.(
        `t3-local scan: skipping ${model.id} (launch profile already present)`,
      );
      skipped.push({ model, reason: "launch profile already present" });
      continue;
    }

    options.log?.(`t3-local scan: adding launch profile ${model.id}`);
    added.push(model);
    if (doc && !options.dryRun) {
      addProfile(doc, candidate);
    }
  }

  let wrote = false;
  if (!options.dryRun && added.length > 0) {
    if (doc) {
      await writeConfig(doc, configPath, existing ?? buildFreshConfig(modelsDir, []));
    } else {
      await writeConfig(null, configPath, buildFreshConfig(modelsDir, added));
    }
    wrote = true;
  }

  return {
    configPath,
    modelsDir,
    discovered,
    added,
    skipped,
    dryRun: !!options.dryRun,
    wrote,
  };
}
