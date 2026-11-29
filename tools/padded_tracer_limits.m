function limits = padded_tracer_limits(lo, hi)
% Pad the data range. Give a uniform tracer a visible interval.
scale = max([1, abs(lo), abs(hi)]);
if hi - lo <= sqrt(eps) * scale
    margin = 0.001 * scale;
else
    margin = 0.02 * (hi - lo);
end
limits = [lo - margin, hi + margin];
end
