import { readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";

test("from reading a conversation to a test that catches the mistake", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 2 })).toContainText("Find where the agent went wrong");
  await page.goto("/#/071");
  await expect(page.getByText("The benchmark says")).toHaveCount(0); // decide first
  await expect(page.getByRole("button", { name: "It went wrong after this" })).toHaveCount(0);

  await page.getByRole("button", { name: "Not solved" }).click();
  await expect(page.getByText("The benchmark says not solved. You agree.")).toBeVisible();
  await expect(page.locator("header")).toContainText("You and the benchmark agree on 1 of 1.");

  const place = page.locator("li.customer", { hasText: "Go ahead and close" }).getByRole("button");
  await place.click();
  await expect(page.locator(".pencil")).toBeVisible();

  const save = page.getByRole("button", { name: "Download the test" });
  await page.getByLabel("Its reply should contain").fill("a");
  await expect(page.getByText("so it would miss the mistake")).toBeVisible();
  await expect(save).toBeDisabled();
  await page.getByLabel("Its reply should contain").fill("");

  await page.getByRole("group", { name: "It should have used" }).getByLabel("get_user_dispute_history_7291").check();
  await expect(page.getByText("so it catches the mistake")).toBeVisible();
  await page.getByLabel("What went wrong").fill("It believed the customer about disputes.");
  await page.getByLabel("Test name").fill("Check disputes before closing");
  const [download] = await Promise.all([page.waitForEvent("download"), save.click()]);
  expect(download.suggestedFilename()).toBe("check-disputes-before-closing.json");
  const saved = JSON.parse(readFileSync(await download.path(), "utf8")) as { expect: { calls: string[] }; recorded: { calls: unknown[] } };
  expect(saved.expect.calls).toEqual(["get_user_dispute_history_7291"]);

  await page.reload();
  await expect(page.locator("header")).toContainText("1 of 85 reviewed."); // kept in this browser
});

test("works on a phone without sideways scrolling", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  for (const at of ["/", "/#/071", "/#/001"]) {
    await page.goto(at);
    await expect(page.getByRole("heading", { level: 2 }).first()).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);
  }
});
