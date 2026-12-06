/** Senter kamera lewat constraint `torch` (Chrome Android; Safari iOS 17.4+). */
export function torchSupported(stream: MediaStream | null): boolean {
  const track = stream?.getVideoTracks()[0]
  if (!track || typeof track.getCapabilities !== 'function') return false
  return Boolean((track.getCapabilities() as MediaTrackCapabilities & { torch?: boolean }).torch)
}

export async function setTorch(stream: MediaStream | null, on: boolean): Promise<boolean> {
  const track = stream?.getVideoTracks()[0]
  if (!track || !torchSupported(stream)) return false
  try {
    await track.applyConstraints({ advanced: [{ torch: on } as MediaTrackConstraintSet] })
    return true
  } catch {
    return false
  }
}
