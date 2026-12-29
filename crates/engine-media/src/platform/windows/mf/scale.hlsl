// One draw per plane. Filter in code space without changing transfer or gamut.
float4 vs(uint vertex : SV_VertexID) : SV_Position {
    return float4(vertex == 1 ? 3 : -1, vertex == 2 ? -3 : 1, 0, 1);
}
Texture2D<float2> src : register(t0);
cbuffer Params : register(b0) { float2 extent; float codes; uint shift; float bias; }

uint2 ps(float4 position : SV_Position) : SV_Target {
    uint w,h;
    src.GetDimensions(w,h);
    float2 ratio = float2(w,h) / extent;
    float2 start = floor(position.xy) * ratio;
    float2 end = min(float2(w,h), (floor(position.xy)+1) * ratio);
    float2 sum = 0;
    [loop] for (int y = int(start.y); y < end.y; ++y) {
        float weight = min(y+1.0,end.y) - max(float(y),start.y);
        [loop] for (int x = int(start.x); x < end.x; ++x) {
            float area = weight * (min(x+1.0,end.x) - max(float(x),start.x));
            sum += src.Load(int3(x,y,0)) * area;
        }
    }
    float2 span = end-start;
    // P010 stores 0..1023 in bits 6..15 of a UNORM16 word.
    return uint2(round(max(0.0, sum * (codes / (span.x*span.y)) + bias))) << shift;
}
