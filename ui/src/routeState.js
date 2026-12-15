// Position of a vehicle along its route at a given playback time.
//
// `segments` come from the backend (/api/compare): each has coords, length_m,
// duration_sec, speed_kmh and a road name. `currentTime` is seconds since
// departure. Once `currentTime` reaches the route's total duration the vehicle
// has arrived: there is no current segment, and `arrived` is true.

export function routeTotals(segments) {
  let durationSec = 0;
  let lengthM = 0;
  for (const seg of segments || []) {
    durationSec += seg.duration_sec;
    lengthM += seg.length_m;
  }
  return { durationSec, lengthM };
}

// Mean speed of the whole trip in km/h (distance over driving time).
export function averageSpeedKmh(segments) {
  const { durationSec, lengthM } = routeTotals(segments);
  return durationSec > 0 ? (lengthM / durationSec) * 3.6 : 0;
}

function bearingBetween(p0, p1) {
  const dy = p1[0] - p0[0];
  const dx = p1[1] - p0[1];
  return Math.atan2(dx, dy) * 180 / Math.PI;
}

export function extractRouteState(segments, currentTime) {
  if (!segments || segments.length === 0) return null;

  const { durationSec } = routeTotals(segments);

  // Arrived: the whole route is completed. Checked first so that a route which
  // ends exactly at the end of playback is not shown as still driving its
  // last road.
  if (currentTime >= durationSec) {
    const completedCoords = segments.flatMap(seg => seg.coords);
    const last = segments[segments.length - 1].coords;
    const currentCoord = completedCoords[completedCoords.length - 1];
    const bearing = last.length >= 2 ? bearingBetween(last[last.length - 2], last[last.length - 1]) : 0;
    return { completedCoords, remainingCoords: [], currentCoord, currentSegment: null, bearing, arrived: true };
  }

  let timeAcc = 0;
  const completedCoords = [];
  const remainingCoords = [];
  let currentSegment = null;
  let currentCoord = null;
  let bearing = 0;

  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    if (currentSegment === null && timeAcc + seg.duration_sec <= currentTime) {
      // Completed segment
      timeAcc += seg.duration_sec;
      completedCoords.push(...seg.coords);
    } else if (currentSegment === null) {
      // Current segment
      currentSegment = seg;
      const timeInSeg = currentTime - timeAcc;
      const fraction = seg.duration_sec === 0 ? 0 : timeInSeg / seg.duration_sec;

      const totalPoints = seg.coords.length;
      if (totalPoints < 2) {
        currentCoord = seg.coords[0];
        completedCoords.push(currentCoord);
        remainingCoords.push(currentCoord);
      } else {
        // Distance-based interpolation for smooth movement across uneven geometry
        let totalDist = 0;
        const dists = [];
        for (let j = 0; j < totalPoints - 1; j++) {
          const p0 = seg.coords[j];
          const p1 = seg.coords[j + 1];
          const d = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
          dists.push(d);
          totalDist += d;
        }

        const targetDist = fraction * totalDist;
        let accum = 0;
        let idx0 = 0;
        let segFraction = 0;

        for (let j = 0; j < dists.length; j++) {
          if (accum + dists[j] >= targetDist || j === dists.length - 1) {
            idx0 = j;
            segFraction = dists[j] === 0 ? 0 : (targetDist - accum) / dists[j];
            segFraction = Math.max(0, Math.min(1, segFraction));
            break;
          }
          accum += dists[j];
        }

        const idx1 = Math.min(idx0 + 1, totalPoints - 1);
        const p0 = seg.coords[idx0];
        const p1 = seg.coords[idx1];

        currentCoord = [
          p0[0] + (p1[0] - p0[0]) * segFraction,
          p0[1] + (p1[1] - p0[1]) * segFraction
        ];
        bearing = bearingBetween(p0, p1);

        completedCoords.push(...seg.coords.slice(0, idx0 + 1), currentCoord);
        remainingCoords.push(currentCoord, ...seg.coords.slice(idx1));
      }
      timeAcc += seg.duration_sec;
    } else {
      // Remaining segment
      remainingCoords.push(...seg.coords);
    }
  }

  return { completedCoords, remainingCoords, currentCoord, currentSegment, bearing, arrived: false };
}
