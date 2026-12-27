import index from "../../samples/index.json";
import { FileSet } from "./fileset";

export interface Sample { id: string; name: string; about: string; entry: string }

export const SAMPLES: Sample[] = index;

// Bundled as addresses only. The files are fetched when a sample is opened.
const ADDRESSES = import.meta.glob<string>("../../samples/*/**/*.{urdf,srdf,stl,dae,glb}", { query: "?url", import: "default", eager: true });

export async function loadSample(sample: Sample): Promise<FileSet> {
  const root = `../../samples/${sample.id}/`;
  const wanted = Object.entries(ADDRESSES).filter(([path]) => path.startsWith(root));
  const found = await Promise.all(wanted.map(async ([path, address]): Promise<[string, Blob]> => {
    const response = await fetch(new URL(address, location.href));
    if (!response.ok) throw new Error(`The sample could not be downloaded (${response.status}).`);
    return [path.slice(root.length), await response.blob()];
  }));
  return new FileSet(found);
}
