import { ReactCompareSlider } from "react-compare-slider";

const labelClass =
  "pointer-events-none absolute top-2 rounded bg-black/70 px-2 py-1 text-sm text-white";

export function Comparison({
  itemOne,
  itemTwo,
  labelOne,
  labelTwo,
}: {
  itemOne: React.ReactNode;
  itemTwo: React.ReactNode;
  labelOne?: string;
  labelTwo?: string;
}) {
  return (
    <ReactCompareSlider
      className="comparison not-prose w-full rounded-lg"
      itemOne={
        <div className="relative h-full">
          {itemOne}
          {labelOne && (
            <span className={`${labelClass} left-2`}>{labelOne}</span>
          )}
        </div>
      }
      itemTwo={
        <div className="relative h-full">
          {itemTwo}
          {labelTwo && (
            <span className={`${labelClass} right-2`}>{labelTwo}</span>
          )}
        </div>
      }
    />
  );
}
