import { render, screen } from "@testing-library/react";
import { DisclaimerBanner, EmptyState, ErrorState, LoadingState } from "./components/ui/StateBlocks";

test("renders UI state blocks cleanly", () => {
  render(
    <div>
      <LoadingState label="Loading MarketLens..." />
      <ErrorState message="Sample network error" />
      <EmptyState title="No matches" detail="Try another ticker" />
      <DisclaimerBanner />
    </div>
  );
  expect(screen.getByText(/Loading MarketLens/i)).toBeInTheDocument();
  expect(screen.getByText(/Sample network error/i)).toBeInTheDocument();
  expect(screen.getByText(/No matches/i)).toBeInTheDocument();
  expect(screen.getByText(/Educational & Research Disclaimer/i)).toBeInTheDocument();
});
