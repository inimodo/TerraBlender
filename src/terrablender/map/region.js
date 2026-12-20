/* global maplibregl, terraBlenderLand */
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const longitude = (value) => ((value + 180) % 360 + 360) % 360 - 180;

const map = new maplibregl.Map({
    container: 'map',
    center: [12, 36],
    zoom: 2,
    maxZoom: 18,
    renderWorldCopies: true,
    style: {
        version: 8,
        sources: {
            land: { type: 'geojson', data: terraBlenderLand, attribution: 'Natural Earth' },
            area: { type: 'geojson', data: { type: 'FeatureCollection', features: [] } },
        },
        layers: [
            { id: 'ocean', type: 'background', paint: { 'background-color': '#182534' } },
            { id: 'land', type: 'fill', source: 'land', paint: { 'fill-color': '#364b50' } },
            { id: 'coast', type: 'line', source: 'land', paint: { 'line-color': '#6f8b86', 'line-width': 1 } },
            { id: 'area', type: 'fill', source: 'area', paint: { 'fill-color': '#72d4ae', 'fill-opacity': 0.3 } },
            { id: 'outline', type: 'line', source: 'area', paint: { 'line-color': '#72d4ae', 'line-width': 2 } },
        ],
    },
});

map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right');
map.addControl(new maplibregl.ScaleControl({ unit: 'metric' }), 'bottom-left');

window.terraBlenderReady = false;
map.once('load', () => { window.terraBlenderReady = true; });
let firstCorner = null;
let selected = null;

function showSelection(bounds) {
    const [west, south, east, north] = bounds;
    const right = east < west ? east + 360 : east;
    const ring = [[west, south], [right, south], [right, north], [west, north], [west, south]];
    map.getSource('area').setData({ type: 'Feature', properties: {}, geometry: { type: 'Polygon', coordinates: [ring] } });
}

map.on('click', ({ lngLat }) => {
    if (!firstCorner) {
        firstCorner = lngLat;
        selected = null;
        map.getCanvas().style.cursor = 'crosshair';
        return;
    }
    const west = Math.min(firstCorner.lng, lngLat.lng);
    const east = Math.max(firstCorner.lng, lngLat.lng);
    const south = Math.min(firstCorner.lat, lngLat.lat);
    const north = Math.max(firstCorner.lat, lngLat.lat);
    selected = [longitude(west), south, longitude(east), north];
    firstCorner = null;
    showSelection(selected);
});

window.terraBounds = () => {
    if (selected) return selected;
    const view = map.getBounds();
    if (view.getEast() - view.getWest() >= 360) {
        return [-179.9999, clamp(view.getSouth(), -90, 90), 179.9999, clamp(view.getNorth(), -90, 90)];
    }
    return [longitude(view.getWest()), clamp(view.getSouth(), -90, 90),
        longitude(view.getEast()), clamp(view.getNorth(), -90, 90)];
};

window.terraSetArea = (bounds) => {
    selected = bounds;
    const [west, south, east, north] = bounds;
    map.fitBounds([[west, south], [east < west ? east + 360 : east, north]], { padding: 38, animate: false });
    showSelection(bounds);
};

window.terraCoverage = (boxes, frame) => {
    const features = boxes.map(([w,s,e,n]) => {
        const right = e < w ? e + 360 : e;
        return {type: 'Feature', properties: {}, geometry: {type: 'LineString',
            coordinates: [[w,s], [right,s], [right,n], [w,n], [w,s]]}};
    });
    const data = {type: 'FeatureCollection', features};
    if (map.getSource('coverage')) {
        map.getSource('coverage').setData(data);
    } else {
        map.addSource('coverage', {type: 'geojson', data});
        map.addLayer({id:'coverage', type:'line', source:'coverage', paint:{'line-color':'#85bfff','line-width':2}});
    }
    const [w,s,e,n] = frame;
    map.fitBounds([[w,s],[e < w ? e+360 : e,n]], {padding:38, animate:false});
};
