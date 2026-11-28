// Issues short-lived client tokens so the browser uploads files straight into
// Vercel Blob. The file never passes through a function, which avoids the
// 4.5 MB function request-body limit and keeps compute costs down.
import { handleUpload } from '@vercel/blob/client';

const ALLOWED_TYPES = [
  'application/pdf',
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  'text/html',
];
const MAX_BYTES = 20 * 1024 * 1024; // 20 MB

export default async function handler(req, res) {
  if (req.method !== 'POST') {
    res.status(405).json({ error: 'method not allowed' });
    return;
  }

  try {
    const json = await handleUpload({
      body: req.body,
      request: req,
      onBeforeGenerateToken: async (pathname, clientPayload) => {
        const expected = process.env.APP_API_KEY;
        if (expected) {
          let apiKey = '';
          try {
            apiKey = JSON.parse(clientPayload || '{}').apiKey || '';
          } catch {
            /* fall through to the check below */
          }
          if (apiKey !== expected) throw new Error('invalid API key');
        }
        if (!/\.(pdf|docx|html?)$/i.test(pathname)) {
          throw new Error('only .pdf, .docx and .html files are accepted');
        }
        return {
          allowedContentTypes: ALLOWED_TYPES,
          maximumSizeInBytes: MAX_BYTES,
          addRandomSuffix: true,
        };
      },
    });
    res.status(200).json(json);
  } catch (error) {
    res.status(400).json({ error: error.message });
  }
}
