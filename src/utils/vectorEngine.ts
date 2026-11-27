import { DocumentChunk, StoredDocument } from '../types';

/**
 * Bag-of-words cosine similarity, offline fallback only. Not embeddings.
 */
export class LocalVectorEngine {
  private static instance: LocalVectorEngine;

  private constructor() {}

  public static getInstance(): LocalVectorEngine {
    if (!LocalVectorEngine.instance) {
      LocalVectorEngine.instance = new LocalVectorEngine();
    }
    return LocalVectorEngine.instance;
  }

  /**
   * Bag-of-words token-vector representation (not embeddings) and cosine similarity across stored chunks
   */
  public searchChunks(
    docs: StoredDocument[],
    query: string,
    topK = 3,
    documentIdFilter?: number
  ): { chunk: DocumentChunk; score: number }[] {
    const allChunks: DocumentChunk[] = [];
    for (const doc of docs) {
      if (doc.status !== 'success') continue;
      if (documentIdFilter && doc.id !== documentIdFilter) continue;
      if (doc.chunks && doc.chunks.length > 0) {
        allChunks.push(...doc.chunks);
      }
    }

    if (allChunks.length === 0) return [];

    const queryTokens = this.tokenize(query);
    if (queryTokens.length === 0) return [];

    const scored = allChunks.map(chunk => {
      const chunkTokens = this.tokenize(chunk.text);
      const similarity = this.calculateCosineSimilarity(queryTokens, chunkTokens);

      // Intent bonus if chunk's filename or key topic appears in query
      let bonus = 0;
      const lowerFileName = chunk.file_name.toLowerCase();
      const lowerQuery = query.toLowerCase();

      if (lowerQuery.includes('bill') && lowerFileName.includes('bill')) bonus += 0.25;
      if (lowerQuery.includes('marksheet') && lowerFileName.includes('marksheet')) bonus += 0.25;
      if (lowerQuery.includes('aadhaar') && lowerFileName.includes('aadhaar')) bonus += 0.25;
      if (lowerQuery.includes('passbook') && lowerFileName.includes('passbook')) bonus += 0.25;
      if (lowerQuery.includes('policy') && lowerFileName.includes('policy')) bonus += 0.25;

      return {
        chunk,
        score: similarity + bonus
      };
    });

    // Sort descending by score
    scored.sort((a, b) => b.score - a.score);

    // Return top K with minimum threshold
    return scored.filter(item => item.score > 0.08).slice(0, topK);
  }

  private tokenize(text: string): string[] {
    return text
      .toLowerCase()
      .replace(/[^a-z0-9\u0900-\u097F\s]/gi, ' ')
      .split(/\s+/)
      .filter(w => w.length > 1);
  }

  private calculateCosineSimilarity(queryTokens: string[], docTokens: string[]): number {
    const qFreq = new Map<string, number>();
    const dFreq = new Map<string, number>();

    for (const t of queryTokens) qFreq.set(t, (qFreq.get(t) || 0) + 1);
    for (const t of docTokens) dFreq.set(t, (dFreq.get(t) || 0) + 1);

    let dotProduct = 0;
    for (const [t, count] of qFreq.entries()) {
      if (dFreq.has(t)) {
        dotProduct += count * dFreq.get(t)!;
      }
    }

    let qMag = 0;
    for (const c of qFreq.values()) qMag += c * c;
    qMag = Math.sqrt(qMag);

    let dMag = 0;
    for (const c of dFreq.values()) dMag += c * c;
    dMag = Math.sqrt(dMag);

    if (qMag === 0 || dMag === 0) return 0;
    return dotProduct / (qMag * dMag);
  }
}

export const vectorEngine = LocalVectorEngine.getInstance();
