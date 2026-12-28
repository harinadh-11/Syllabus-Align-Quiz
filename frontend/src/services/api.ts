// @ts-ignore
const API = import.meta.env.VITE_API_URL ?? 'http://localhost:8000/api';
export async function request<T>(path:string, init?:RequestInit):Promise<T>{const r=await fetch(`${API}${path}`,init);if(!r.ok)throw new Error((await r.json()).detail??`Request failed: ${r.status}`);return r.status===204?undefined as T:r.json();}
export {API};
